"""多视图 RGB-D + 真实相机位姿（c2w）数据集，供 NeRF 在世界系下体渲染。

manifest 为 JSON，示例见 configs/multiview_manifest.example.json。
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.utils.camera_geometry import scale_intrinsics


def _load_c2w(frame: dict[str, Any]) -> np.ndarray:
    if "c2w" in frame:
        m = np.asarray(frame["c2w"], dtype=np.float64)
    elif "transform_matrix" in frame:
        m = np.asarray(frame["transform_matrix"], dtype=np.float64)
    else:
        raise KeyError("帧字典需包含 c2w 或 transform_matrix（4x4 相机到世界）")
    if m.shape != (4, 4):
        raise ValueError(f"位姿需为 4x4，当前 {m.shape}")
    return m


class MultiViewSceneDataset(Dataset):
    """
    每个样本：同一场景的 V 个视角，共享内参（resize 后同步缩放 K）。

    返回字段（与单视图训练兼容）：
    - rgb: (3,H,W) 参考视角（第 0 个），供 depth_net / global 分支
    - depth / depth_valid_mask: 参考视角
    - mv_rgb: (V,3,H,W)，mv_depth: (V,1,H,W)，mv_valid: (V,1,H,W)
    - mv_c2w: (V,4,4) float32，世界系位姿（与 manifest 一致）
    - K: (3,3) float32，已按 image_size 缩放
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        image_size: tuple[int, int] = (256, 256),
        num_views: int = 4,
        split: str = "train",
        train_ratio: float = 0.9,
        seed: int = 42,
        random_view_order: bool = True,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path).resolve()
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.num_views = max(2, int(num_views))
        self.split = split
        self.train_ratio = float(train_ratio)
        self.seed = int(seed)
        self.random_view_order = bool(random_view_order)

        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"manifest 不存在: {self.manifest_path}")

        with open(self.manifest_path, encoding="utf-8") as f:
            root = json.load(f)

        self.scenes = self._parse_manifest(root)
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(self.scenes))
        cut = int(len(self.scenes) * self.train_ratio)
        if split == "train":
            idx = perm[:cut] if cut > 0 else perm
        else:
            idx = perm[cut:] if cut < len(self.scenes) else perm
        self._scene_indices = idx.tolist()
        if not self._scene_indices:
            raise ValueError("划分结果为空：请检查 manifest 中场景数量与 train_ratio")

    def _parse_manifest(self, root: Any) -> list[dict[str, Any]]:
        if isinstance(root, dict) and "scenes" in root:
            entries = root["scenes"]
        elif isinstance(root, list):
            entries = root
        else:
            raise ValueError("manifest 根节点应为 {scenes:[...]} 或场景数组")

        scenes: list[dict[str, Any]] = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            base = Path(item.get("root", "."))
            if not base.is_absolute():
                base = (self.manifest_path.parent / base).resolve()

            intr = item.get("intrinsics") or item
            w0 = int(intr["width"])
            h0 = int(intr["height"])
            fx = float(intr["fx"])
            fy = float(intr["fy"])
            cx = float(intr["cx"])
            cy = float(intr["cy"])
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

            frames_in = item.get("frames") or []
            frames: list[dict[str, Any]] = []
            for fr in frames_in:
                rgb_p = base / str(fr["rgb"])
                depth_key = fr.get("depth") or fr.get("depth_path")
                if depth_key is None:
                    raise KeyError("每帧需包含 rgb 与 depth（或 depth_path）")
                dep_p = base / str(depth_key)
                c2w = _load_c2w(fr)
                if not rgb_p.is_file():
                    raise FileNotFoundError(f"RGB 不存在: {rgb_p}")
                if not dep_p.is_file():
                    raise FileNotFoundError(f"深度不存在: {dep_p}")
                frames.append({"rgb": rgb_p, "depth": dep_p, "c2w": c2w})

            if len(frames) < self.num_views:
                raise ValueError(
                    f"场景 {base} 仅 {len(frames)} 帧，少于 num_views={self.num_views}"
                )
            scenes.append(
                {
                    "base": base,
                    "K": K,
                    "orig_hw": (h0, w0),
                    "frames": frames,
                }
            )
        if not scenes:
            raise ValueError("manifest 中无有效场景")
        return scenes

    def __len__(self) -> int:
        return len(self._scene_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        si = self._scene_indices[index]
        scene = self.scenes[si]
        frames = scene["frames"]
        K0 = torch.from_numpy(scene["K"]).float()
        hn, wn = self.image_size
        K_scaled = scale_intrinsics(K0, scene["orig_hw"], (hn, wn))

        rng = random.Random(self.seed + index)
        if self.random_view_order:
            choices = list(range(len(frames)))
            rng.shuffle(choices)
            pick = choices[: self.num_views]
        else:
            start = rng.randint(0, len(frames) - self.num_views)
            pick = list(range(start, start + self.num_views))

        mv_rgb: list[torch.Tensor] = []
        mv_dep: list[torch.Tensor] = []
        mv_val: list[torch.Tensor] = []
        mv_c2w: list[torch.Tensor] = []

        to_tensor = transforms.ToTensor()

        for j in pick:
            fr = frames[j]
            rgb_pil = Image.open(fr["rgb"]).convert("RGB")
            rgb_pil = rgb_pil.resize((wn, hn), Image.BILINEAR)
            dep_pil = Image.open(fr["depth"])
            dep_pil = dep_pil.resize((wn, hn), Image.NEAREST)
            dep = np.asarray(dep_pil, dtype=np.float32)
            dep = np.ascontiguousarray(dep).copy()

            rgb_t = to_tensor(rgb_pil)
            dep_t = torch.from_numpy(dep).unsqueeze(0)
            valid = torch.isfinite(dep_t) & (dep_t > 0)

            mv_rgb.append(rgb_t)
            mv_dep.append(dep_t)
            mv_val.append(valid)
            mv_c2w.append(torch.from_numpy(fr["c2w"]).float())

        rgb_stack = torch.stack(mv_rgb, dim=0)
        dep_stack = torch.stack(mv_dep, dim=0)
        val_stack = torch.stack(mv_val, dim=0)
        pose_stack = torch.stack(mv_c2w, dim=0)

        return {
            "rgb": rgb_stack[0],
            "depth": dep_stack[0],
            "depth_valid_mask": val_stack[0],
            "mv_rgb": rgb_stack,
            "mv_depth": dep_stack,
            "mv_valid": val_stack,
            "mv_c2w": pose_stack,
            "K": K_scaled.float(),
            "index": torch.tensor(index, dtype=torch.long),
        }
