"""针孔相机：内参 K + 相机到世界位姿 c2w → 世界系射线（与流水线相机约定一致：+X 右，+Y 下，+Z 前）。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pinhole_rays_world(
    K: torch.Tensor,
    c2w: torch.Tensor,
    height: int,
    width: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    参数
    ----
    K: (3, 3) 或 (B, 3, 3)，像素坐标 u 向右、v 向下（与 torchvision / 常见数据集一致）。
    c2w: (4, 4) 或 (B, 4, 4)，相机坐标系到世界坐标系（列向量约定：x_w = R x_c + t）。
    height, width: 射线网格分辨率（与图像一致）。

    返回
    ----
    rays_o: (B, H*W, 3)，rays_d: (B, H*W, 3) 单位方向。
    """
    if K.dim() == 2:
        K = K.unsqueeze(0)
    if c2w.dim() == 2:
        c2w = c2w.unsqueeze(0)
    b = int(K.shape[0])
    if c2w.shape[0] == 1 and b > 1:
        c2w = c2w.expand(b, -1, -1)
    if K.shape[0] == 1 and b > 1:
        K = K.expand(b, -1, -1)

    dev = device or K.device
    dt = dtype or K.dtype
    K = K.to(device=dev, dtype=dt)
    c2w = c2w.to(device=dev, dtype=dt)

    ys, xs = torch.meshgrid(
        torch.arange(height, device=dev, dtype=dt),
        torch.arange(width, device=dev, dtype=dt),
        indexing="ij",
    )
    u = xs.reshape(1, -1).expand(b, -1)
    v = ys.reshape(1, -1).expand(b, -1)

    fx = K[:, 0, 0].unsqueeze(-1)
    fy = K[:, 1, 1].unsqueeze(-1)
    cx = K[:, 0, 2].unsqueeze(-1)
    cy = K[:, 1, 2].unsqueeze(-1)

    x_c = (u - cx) / fx
    y_c = (v - cy) / fy
    z_c = torch.ones_like(x_c)
    d_cam = torch.stack([x_c, y_c, z_c], dim=-1)
    d_cam = F.normalize(d_cam, dim=-1)

    R = c2w[:, :3, :3]
    t = c2w[:, :3, 3]
    rays_o = t.unsqueeze(1).expand(-1, height * width, -1).contiguous()
    rays_d = torch.bmm(d_cam, R.transpose(1, 2))
    rays_d = F.normalize(rays_d, dim=-1)
    return rays_o, rays_d


def scale_intrinsics(
    K: torch.Tensor,
    orig_hw: tuple[int, int],
    new_hw: tuple[int, int],
) -> torch.Tensor:
    """按 resize 比例缩放 fx, fy, cx, cy（orig/new 均为 (H, W)）。"""
    ho, wo = orig_hw
    hn, wn = new_hw
    sx = float(wn) / float(wo)
    sy = float(hn) / float(ho)
    out = K.clone()
    out[0, 0] *= sx
    out[1, 1] *= sy
    out[0, 2] *= sx
    out[1, 2] *= sy
    return out
