"""NYU Depth V2 数据加载（支持 .mat 标注集或 sync 目录结构）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _mat_file_is_hdf5(mat_path: Path) -> bool:
    """MAT v7.3 为 HDF5；此类文件 scipy.loadmat 无法整包读入，应走 h5py 懒加载。"""
    try:
        with open(mat_path, "rb") as f:
            return f.read(8) == b"\x89HDF\r\n\x1a\n"
    except OSError:
        return False


def _load_labeled_mat(mat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import scipy.io as sio

    raw = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    if "images" not in raw or "depths" not in raw:
        raise KeyError(f"mat 中缺少 images/depths 字段: {mat_path}")
    imgs = raw["images"]
    depths = raw["depths"]
    if imgs.ndim == 4 and depths.ndim == 3:
        return imgs, depths
    if imgs.ndim == 4 and depths.ndim == 4:
        return imgs, depths[:, 0] if depths.shape[1] == 1 else depths.squeeze(1)
    # 常见布局: object 数组，长度 N，每项 HxWx3 / HxW
    if imgs.dtype == object:
        n = imgs.shape[0] if imgs.ndim == 1 else imgs.size
        img_list = [np.asarray(imgs[i]) for i in range(n)]
        dep_list = [np.asarray(depths[i]) for i in range(n)]
        return np.stack(img_list, axis=0), np.stack(dep_list, axis=0)
    return np.asarray(imgs), np.asarray(depths)


class NYUDepthV2Dataset(Dataset):
    """
    NYU Depth V2：
    - mat 模式：`nyu_depth_v2_labeled.mat` 中 RGB 与深度对齐样本。
    - sync 模式：根目录下 `scene/rgb/*.png` 与 `scene/depth/*.png`（文件名需可配对）。

    split 为 train/val 时，若存在 `configs/eigen_train.txt` / `eigen_test.txt`（索引行，0-based），
    则按官方常用划分；否则 mat 模式默认前 80% / 后 20%。
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_size: tuple[int, int] = (224, 304),
        mode: str = "mat",
        mat_filename: str = "nyu_depth_v2_labeled.mat",
        mat_path: Optional[str | Path] = None,
        transform_rgb: Optional[Callable[..., Any]] = None,
        eigen_split_dir: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.image_size = image_size  # H, W
        self.mode = mode

        if mode == "mat":
            if mat_path is not None:
                resolved_mat = Path(mat_path)
            elif (self.root / mat_filename).is_file():
                resolved_mat = self.root / mat_filename
            elif Path(mat_filename).is_file():
                resolved_mat = Path(mat_filename)
            else:
                resolved_mat = self.root / mat_filename
            if not resolved_mat.is_file():
                try:
                    abs_show = resolved_mat.resolve()
                except OSError:
                    abs_show = resolved_mat
                raise FileNotFoundError(
                    f"未找到 mat 文件: {resolved_mat}\n"
                    f"  （解析后绝对路径: {abs_show}）\n"
                    "请下载 NYU Depth V2 labeled 的 nyu_depth_v2_labeled.mat，"
                    "放到上述目录，或在 configs/default.yaml 里把 data.mat_path 设为该文件的绝对路径。\n"
                    "若使用相对路径，train_depth.py 会以项目根目录（含 configs/ 的 3D_product）为基准解析。"
                )
            mat_path = resolved_mat
            self._labeled_mat_path = Path(mat_path).resolve()
            # v7.3（HDF5）mat 需要用 h5py；v7.2 才能用 scipy.io.loadmat
            self._h5_file = None
            self._images_ds = None
            self._depths_ds = None
            self._mat_indices = None
            if _mat_file_is_hdf5(Path(mat_path)):
                self._init_mat_h5py(Path(mat_path), eigen_split_dir)
            else:
                try:
                    images, depths = _load_labeled_mat(Path(mat_path))
                    indices = self._resolve_indices(images.shape[0], eigen_split_dir)
                    self._images = images[indices]
                    self._depths = depths[indices]
                except NotImplementedError:
                    self._init_mat_h5py(Path(mat_path), eigen_split_dir)
        elif mode == "sync":
            pairs = self._collect_sync_pairs(self.root)
            n = len(pairs)
            indices = self._resolve_indices(n, eigen_split_dir)
            self._pairs = [pairs[i] for i in indices]
            self._images = None
            self._depths = None
        else:
            raise ValueError(f"未知 mode: {mode}")

        self._sync_pairs: Optional[list[tuple[Path, Path]]] = getattr(self, "_pairs", None)
        self.transform_rgb = transform_rgb
        self.depth_resize = transforms.Resize(image_size, interpolation=transforms.InterpolationMode.NEAREST)

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        # DataLoader 多进程会 pickle 数据集；h5py 句柄不可序列化，在子进程里重新打开文件。
        d.pop("_h5_file", None)
        d.pop("_images_ds", None)
        d.pop("_depths_ds", None)
        return d

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self.mode != "mat":
            return
        if self._mat_indices is None or self._images is not None:
            return
        path = getattr(self, "_labeled_mat_path", None)
        if path is None or not Path(path).is_file():
            raise RuntimeError(
                "NYUDepthV2Dataset 无法在 DataLoader 子进程中恢复：缺少可读的 _labeled_mat_path。"
                "请使用 num_workers=0，或升级本仓库中的 src/data/nyu_depth_v2.py。"
            )
        try:
            import h5py  # type: ignore
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "子进程加载 NYU mat 需要 h5py。请执行：pip install h5py"
            ) from e
        f = h5py.File(str(path), "r")
        self._h5_file = f
        self._images_ds = f["images"]
        self._depths_ds = f["depths"]

    def _init_mat_h5py(self, mat_path: Path, eigen_split_dir: Optional[str | Path]) -> None:
        try:
            import h5py  # type: ignore
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "缺少依赖 h5py：NYU Depth V2 labeled mat 若为 v7.3（HDF5）需要 h5py 读取。"
                "请在项目根目录安装：pip install -r requirements.txt"
            ) from e

        f = h5py.File(str(mat_path), "r")
        if "images" not in f or "depths" not in f:
            keys = list(f.keys())
            raise KeyError(f"h5py 读取失败：在 mat 中找不到 images/depths 字段。keys={keys}")

        images_ds = f["images"]
        depths_ds = f["depths"]

        total = int(images_ds.shape[0])
        indices = self._resolve_indices(total, eigen_split_dir)

        # 懒加载：仅保留 h5 数据集句柄 + 索引映射
        self._h5_file = f
        self._images_ds = images_ds
        self._depths_ds = depths_ds
        self._mat_indices = indices
        self._images = None
        self._depths = None

    def __del__(self) -> None:
        h5 = getattr(self, "_h5_file", None)
        if h5 is not None:
            try:
                h5.close()
            except Exception:
                pass

    def _resolve_indices(
        self,
        total: int,
        eigen_split_dir: Optional[str | Path],
    ) -> np.ndarray:
        base = Path(eigen_split_dir) if eigen_split_dir else Path(__file__).resolve().parents[2] / "configs"
        train_f = base / "eigen_train.txt"
        test_f = base / "eigen_test.txt"
        if self.split == "train" and train_f.is_file():
            idx = np.loadtxt(train_f, dtype=np.int64)
            return idx[(idx >= 0) & (idx < total)]
        if self.split == "val" and test_f.is_file():
            idx = np.loadtxt(test_f, dtype=np.int64)
            return idx[(idx >= 0) & (idx < total)]
        rng = np.random.default_rng(42)
        perm = rng.permutation(total)
        cut = int(total * 0.8)
        part = perm[:cut] if self.split == "train" else perm[cut:]
        return np.sort(part)

    @staticmethod
    def _collect_sync_pairs(root: Path) -> list[tuple[Path, Path]]:
        pairs: list[tuple[Path, Path]] = []
        for scene in sorted(root.iterdir()):
            if not scene.is_dir():
                continue
            rgb_dir = scene / "rgb"
            dep_dir = scene / "depth"
            if not rgb_dir.is_dir() or not dep_dir.is_dir():
                continue
            for rp in sorted(rgb_dir.glob("*.png")):
                dp = dep_dir / rp.name
                if dp.is_file():
                    pairs.append((rp, dp))
        if not pairs:
            raise FileNotFoundError(f"sync 模式下未找到 rgb/depth 配对: {root}")
        return pairs

    def __len__(self) -> int:
        if self.mode == "mat":
            if self._mat_indices is not None:
                return int(len(self._mat_indices))
            return int(self._images.shape[0])
        return len(self._sync_pairs or [])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.mode == "mat":
            if self._mat_indices is not None and self._images_ds is not None and self._depths_ds is not None:
                real_idx = int(self._mat_indices[index])
                rgb = np.asarray(self._images_ds[real_idx])
                dep = np.asarray(self._depths_ds[real_idx], dtype=np.float32)
            else:
                rgb = np.asarray(self._images[index])
                dep = np.asarray(self._depths[index], dtype=np.float32)
        else:
            assert self._sync_pairs is not None
            rp, dp = self._sync_pairs[index]
            rgb = np.asarray(Image.open(rp).convert("RGB"))
            dep = np.asarray(Image.open(dp), dtype=np.float32)

        # 统一 RGB 到 HWC=3 通道
        if rgb.ndim != 3:
            raise ValueError(f"RGB 维度异常: {rgb.shape}")
        if rgb.shape[2] == 3:
            pass
        elif rgb.shape[0] == 3:
            rgb = np.transpose(rgb, (1, 2, 0))
        else:
            raise ValueError(f"RGB 形状异常: {rgb.shape}，期望 HWC=3 或 CHW=3")

        # 深度可能带额外通道：H,W,1 -> H,W
        if dep.ndim == 3 and dep.shape[-1] == 1:
            dep = dep[..., 0]

        rgb_f = rgb.astype(np.float32)
        # v7.3 里 RGB 可能是 float(0,1) 或 uint8(0,255)，这里做稳健转换
        if np.nanmax(rgb_f) <= 1.0:
            rgb_u8 = (np.clip(rgb_f, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        else:
            rgb_u8 = np.clip(rgb_f, 0.0, 255.0).round().astype(np.uint8)

        rgb_pil = Image.fromarray(rgb_u8)
        rgb_pil = rgb_pil.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        dep_pil = Image.fromarray(dep)
        dep_pil = dep_pil.resize((self.image_size[1], self.image_size[0]), Image.NEAREST)
        dep = np.asarray(dep_pil, dtype=np.float32)
        # 确保 numpy 数组可写，避免 torch.from_numpy(non-writable) 警告
        dep = np.ascontiguousarray(dep).copy()

        if self.transform_rgb is not None:
            rgb_t = self.transform_rgb(rgb_pil)
        else:
            rgb_t = transforms.ToTensor()(rgb_pil)

        # h5py 读取得到的 numpy 数组可能是非可写的；复制一份让 torch.from_numpy 可安全工作
        dep_t = torch.from_numpy(dep).unsqueeze(0)
        valid = torch.isfinite(dep_t) & (dep_t > 0)

        return {
            "rgb": rgb_t,
            "depth": dep_t,
            "depth_valid_mask": valid,
            "index": torch.tensor(index, dtype=torch.long),
        }
