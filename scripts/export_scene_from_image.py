"""单张 RGB 图跑完整流水线，并在 3DGS 后导出「场景」文件（渲染图 + 点云 PLY 等）。

若 configs 中 image_size 很大，全局 Transformer 可能 OOM，可临时改为较小 H×W（且满足 ViT patch 整除）。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from torchvision import transforms

from src.pipeline.scene_pipeline import build_pipeline_from_config_path, load_yaml_config
from src.utils.scene_export import export_scene_artifacts


def _try_load_state_dict(module: torch.nn.Module, state_dict: dict, label: str) -> bool:
    """与当前代码结构不一致的旧 checkpoint 会失败，跳过该子模块并继续导出。"""
    try:
        module.load_state_dict(state_dict)
        return True
    except RuntimeError as e:
        print(f"[export] 警告：未加载 {label}（与当前模型结构不匹配或键不完整）。将使用随机初始化。\n  原因: {e}", flush=True)
        return False


def main() -> None:
    p = argparse.ArgumentParser(description="单图 → 深度/NeRF/3DGS → 导出场景图与点云")
    p.add_argument("--image", type=str, required=True, help="输入 RGB 图片路径")
    p.add_argument("--out_dir", type=str, default=str(ROOT / "outputs" / "scene_export"))
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--prefix", type=str, default="scene")
    p.add_argument("--depth_ckpt", type=str, default="", help="可选：加载深度网络 checkpoint（depth_latest.pt），用于提升 pred_depth。")
    p.add_argument("--global_ckpt", type=str, default="", help="可选：加载 global_latest.pt（depth+nerf+global_tx），用于提升全局依赖与 NeRF 输出。")
    p.add_argument("--no_auto_ckpt", action="store_true", help="关闭默认自动加载 checkpoints/*_best.pt 或 *_latest.pt。")
    p.add_argument(
        "--image_size",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="覆盖 yaml 中 data.image_size，仅影响本次导出（避免 1024 + global_tx 在 CPU 上 OOM）。",
    )
    p.add_argument(
        "--no_sd",
        action="store_true",
        help="本次导出关闭 Stable Diffusion（不联网下载、更快；enhanced_rgb 等于 fused_rgb）。",
    )
    args = p.parse_args()

    img_path = Path(args.image)
    if not img_path.is_file():
        raise SystemExit(f"找不到图片: {img_path.resolve()}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()

    raw_cfg = load_yaml_config(args.config)
    _hub = str((raw_cfg.get("stable_diffusion") or {}).get("hub_endpoint", "")).strip()
    if _hub:
        os.environ["HF_ENDPOINT"] = _hub.rstrip("/")
        print(f"[export] HF_ENDPOINT={os.environ['HF_ENDPOINT']}", flush=True)

    img_hw = None
    if args.image_size is not None:
        img_hw = (int(args.image_size[0]), int(args.image_size[1]))
    flag_over = {"stable_diffusion_enhance": False} if args.no_sd else None
    pipe = build_pipeline_from_config_path(
        args.config,
        image_size_override=img_hw,
        pipeline_flag_overrides=flag_over,
    )
    train_dev = str(raw_cfg.get("train", {}).get("device", "cuda")).lower()
    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if train_dev == "cuda" and cuda_ok else "cpu")
    if train_dev == "cuda" and not cuda_ok:
        _tc = getattr(torch.version, "cuda", None)
        print(
            "[export] 配置 train.device=cuda，但 torch.cuda.is_available()=False，已退回 CPU。"
            f" python={sys.executable} torch={torch.__version__} torch.version.cuda={_tc}。"
            " 常见原因：当前解释器装的是 CPU 版 PyTorch，或用的不是项目 venv（请 where python 核对）。"
            " GPU 版需从 pytorch.org 的 cu124/cu128 等索引安装；见 requirements-3dgs.txt。",
            flush=True,
        )
    pipe = pipe.to(device)

    checkpoint_dir = ROOT / "checkpoints"
    auto_global = False
    auto_depth = False
    if not args.no_auto_ckpt:
        # 优先 global_best/global_latest（它包含 depth+nerf+global_tx）
        global_best = checkpoint_dir / "global_best.pt"
        global_latest = checkpoint_dir / "global_latest.pt"
        if (not args.global_ckpt) and global_best.is_file():
            args.global_ckpt = str(global_best)
            auto_global = True
        elif (not args.global_ckpt) and global_latest.is_file():
            args.global_ckpt = str(global_latest)
            auto_global = True

        # 如果没有 global_ckpt（或选择了 no_auto），再加载 depth_best/depth_latest
        if (not args.global_ckpt) and (not args.depth_ckpt):
            depth_best = checkpoint_dir / "depth_best.pt"
            depth_latest = checkpoint_dir / "depth_latest.pt"
            if depth_best.is_file():
                args.depth_ckpt = str(depth_best)
                auto_depth = True
            elif depth_latest.is_file():
                args.depth_ckpt = str(depth_latest)
                auto_depth = True

    if args.global_ckpt:
        ckpt_path = Path(args.global_ckpt)
        if not ckpt_path.is_absolute():
            ckpt_path = (ROOT / ckpt_path).resolve()
        ckpt = torch.load(ckpt_path, map_location=device)
        if "depth_net" in ckpt:
            _try_load_state_dict(pipe.depth_net, ckpt["depth_net"], "depth_net")
        if "nerf" in ckpt:
            _try_load_state_dict(pipe.nerf, ckpt["nerf"], "nerf")
        if "global_tx" in ckpt:
            _try_load_state_dict(pipe.global_tx, ckpt["global_tx"], "global_tx")
    elif args.depth_ckpt:
        ckpt_path = Path(args.depth_ckpt)
        if not ckpt_path.is_absolute():
            ckpt_path = (ROOT / ckpt_path).resolve()
        ckpt = torch.load(ckpt_path, map_location=device)
        if "depth_net" in ckpt:
            _try_load_state_dict(pipe.depth_net, ckpt["depth_net"], "depth_net")

    if auto_global or auto_depth:
        # 简单提示，便于你确认到底加载了哪个权重（避免“加载了但其实没生效”）
        print(f"[auto_ckpt] global_ckpt={args.global_ckpt or ''} depth_ckpt={args.depth_ckpt or ''}")
    pipe.eval()

    _do_gs = bool(pipe.cfg.pipeline_flags.get("gaussian_splat", True))
    _rast = bool(pipe.cfg.gsplat.get("rasterize", True))
    try:
        import gsplat  # noqa: F401

        _gsplat_ok = True
    except ImportError:
        _gsplat_ok = False
    print(
        f"[export] device={device} pipeline.gaussian_splat={_do_gs} gsplat.rasterize={_rast} "
        f"gsplat_import_ok={_gsplat_ok}",
        flush=True,
    )
    if _do_gs and _rast and device.type != "cuda":
        print("[export] 提示：当前非 CUDA，gsplat 光栅化会被跳过，不会生成 *_gs_render.png。", flush=True)
    if _do_gs and _rast and not _gsplat_ok:
        print("[export] 提示：未安装 gsplat，光栅化跳过。可安装：pip install -r requirements-3dgs.txt", flush=True)

    pil = Image.open(img_path).convert("RGB")
    t = transforms.ToTensor()(pil).unsqueeze(0).to(device)
    batch = {"rgb": t}

    with torch.no_grad():
        out = pipe(batch)

    gsr = out.get("gs_rasterized")
    gsr_ok = bool(gsr.item()) if torch.is_tensor(gsr) else bool(gsr)
    has_render = out.get("gs_render_rgb") is not None
    print(f"[export] forward 完成: gs_rasterized={gsr_ok} gs_render_rgb={'有' if has_render else '无'}", flush=True)
    gs_err = out.get("gs_raster_error")
    if _do_gs and _rast and device.type == "cuda" and not gsr_ok and gs_err:
        print(f"[export] gsplat 光栅化失败原因: {gs_err}", flush=True)
        _ge = str(gs_err).lower()
        if "ninja" in _ge and "missing" in _ge and any(ord(c) > 127 for c in str(ROOT.resolve())):
            print(
                "[export] 提示：源文件实际存在，但 ninja 在 Windows 上常无法处理「含中文等非 ASCII 的工程路径」。"
                "请把项目复制到纯英文路径（例如 D:\\work\\3D_product）并在该路径下使用 venv，"
                "或执行 subst X: \"你的工程父目录\" 后用 X: 盘符进入工程再运行本脚本。",
                flush=True,
            )

    paths = export_scene_artifacts(out, out_dir, prefix=args.prefix)
    print("已导出:")
    for x in paths:
        print(" ", x)


if __name__ == "__main__":
    main()
