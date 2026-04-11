"""单次前向烟测：验证环境与模块串联（无需真实 NYU 数据文件）。

使用较小分辨率，避免 CrossViewTransformer 对 H×W 序列做标准自注意力时 O((HW)²) 显存/内存爆炸
（训练全分辨率时应对 global_fusion 换为降采样 / 线性注意力等）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.pipeline.scene_pipeline import SceneReconstructionPipeline, PipelineConfig


def main() -> None:
    cfg = PipelineConfig(
        image_size=(96, 96),
        pipeline_flags={
            "depth_transformer": True,
            "nerf_middle": True,
            "global_transformer": True,
            "stable_diffusion_enhance": False,
            "gaussian_splat": True,
        },
        device="cuda" if torch.cuda.is_available() else "cpu",
        rgb_normalize="imagenet",
        global_tx_downsample=4,
        gsplat={},
    )
    pipe = SceneReconstructionPipeline(cfg).to(torch.device(cfg.device))
    pipe.eval()
    b = 1
    h, w = cfg.image_size
    batch = {"rgb": torch.rand(b, 3, h, w, device=cfg.device)}
    with torch.no_grad():
        out = pipe(batch)
    shapes = {}
    for k, v in out.items():
        if torch.is_tensor(v):
            shapes[k] = tuple(v.shape)
        elif v is None:
            shapes[k] = None
        else:
            shapes[k] = v
    print("smoke ok:", shapes)


if __name__ == "__main__":
    main()
