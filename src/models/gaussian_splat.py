"""3D Gaussian Splatting：优先使用 gsplat 可微光栅化；无 CUDA / 未安装 gsplat 时回退占位。"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GaussianInitPack:
    means: torch.Tensor
    colors: torch.Tensor
    """gsplat 渲染的 RGB，形状 (B, 3, H, W)。未渲染时为 None。"""
    render_rgb: Optional[torch.Tensor] = None
    """是否实际调用了 gsplat 光栅化。"""
    rasterized: bool = False
    """光栅化失败时记录首条异常信息（便于导出脚本打印）；成功时为 None。"""
    raster_error: Optional[str] = None


def _prepend_cuda_bin_to_path() -> None:
    """gsplat 在 Windows 上把 ``bin/nvcc`` 当作文件名检测工具链（实际是 ``nvcc.exe``），且依赖 PATH 里的 ``nvcc`` 作为回退；这里预先补上 CUDA bin，避免误报 “No CUDA toolkit found”。"""
    try:
        from torch.utils.cpp_extension import _find_cuda_home

        home = _find_cuda_home()
        if not home:
            return
        bin_dir = os.path.join(home, "bin")
        if not os.path.isdir(bin_dir):
            return
        path = os.environ.get("PATH", "")
        parts = path.split(os.pathsep)
        if bin_dir in parts:
            return
        os.environ["PATH"] = bin_dir + os.pathsep + path
    except Exception:
        pass


def _import_gsplat_rasterization():
    _prepend_cuda_bin_to_path()
    try:
        from gsplat import rasterization

        return rasterization
    except ImportError:
        return None


def _pinhole_K(width: int, height: int, fov_deg: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    fov = math.radians(fov_deg)
    fx = 0.5 * float(width) / math.tan(0.5 * fov)
    fy = fx
    cx = (float(width) - 1.0) * 0.5
    cy = (float(height) - 1.0) * 0.5
    return torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    )


class GaussianSplatBridge(nn.Module):
    """
    从 RGB + 深度图采样 3D 点，构造各向同性高斯，调用 gsplat 渲染到图像平面。
    依赖：``pip install gsplat``（需 CUDA；Windows 可参考 https://docs.gsplat.studio 的 whl）。
    """

    def __init__(
        self,
        num_points: int = 8192,
        rasterize: bool = True,
        fov_deg: float = 60.0,
        min_depth: float = 1e-3,
        base_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_points = num_points
        self.rasterize = rasterize
        self.fov_deg = fov_deg
        self.min_depth = min_depth
        self.base_scale = base_scale

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> GaussianInitPack:
        b, _, h, w = rgb.shape
        device = rgb.device
        dtype = rgb.dtype

        # means/colors 只要 depth 可用就应当是“可解释”的（即使 gsplat 渲染失败也要给出结构化点云）
        raster_fn = _import_gsplat_rasterization()
        do_raster = bool(self.rasterize) and (raster_fn is not None) and device.type == "cuda"

        means_list: list[torch.Tensor] = []
        colors_list: list[torch.Tensor] = []
        render_list: list[torch.Tensor] = []

        n = min(int(self.num_points), h * w)
        flat = torch.randperm(h * w, device=device)[:n]
        v = (flat // w).long()
        u = (flat % w).long()

        # 光栅化所需的相机/视图矩阵
        if do_raster:
            K = _pinhole_K(w, h, self.fov_deg, device, dtype)
            viewmat = torch.eye(4, device=device, dtype=dtype)
        else:
            # depth 反投影需要 fx/fy/cx/cy；避免依赖 K 也可以，但这里复用 K 的计算
            K = _pinhole_K(w, h, self.fov_deg, device, dtype)
            viewmat = None

        fx = K[0, 0]
        fy = K[1, 1]
        cx = (float(w) - 1.0) * 0.5
        cy = (float(h) - 1.0) * 0.5

        render_ok_all = True
        raster_error: Optional[str] = None
        for bi in range(b):
            z = depth[bi, 0, v, u].clamp(min=self.min_depth)
            u_f = u.to(dtype)
            v_f = v.to(dtype)
            x = (u_f - cx) * z / fx
            y = (v_f - cy) * z / fy
            means_i = torch.stack([x, y, z], dim=-1)  # (n,3)

            cols = rgb[bi, :, v, u].T.contiguous()  # (n,3)
            cols = cols.clamp(0.0, 1.0)

            means_list.append(means_i)
            colors_list.append(cols)

            if not do_raster:
                continue

            quats = torch.zeros(n, 4, device=device, dtype=dtype)
            quats[:, 0] = 1.0
            quats = F.normalize(quats, dim=-1)
            scales = torch.full((n, 3), self.base_scale, device=device, dtype=dtype)
            opacities = torch.full((n,), 0.9, device=device, dtype=dtype)

            try:
                colors_rast, _, _ = raster_fn(
                    means_i,
                    quats,
                    scales,
                    opacities,
                    cols,
                    viewmat.unsqueeze(0),
                    K.unsqueeze(0),
                    w,
                    h,
                    packed=False,
                )
            except Exception as e:
                render_ok_all = False
                if raster_error is None:
                    msg = f"{type(e).__name__}: {e}"
                    raster_error = msg if len(msg) <= 800 else msg[:800] + "…"
                continue

            cr = colors_rast
            if cr.dim() == 4:
                img = cr[0]
            else:
                img = cr
            if img.dim() == 3 and img.shape[0] == 3:
                chw = img[:3]
            elif img.dim() == 3 and img.shape[-1] >= 3:
                chw = img[..., :3].permute(2, 0, 1)
            else:
                chw = img.reshape(h, w, -1)[..., :3].permute(2, 0, 1)

            render_list.append(chw)

        means_b = torch.stack(means_list, dim=0)
        colors_b = torch.stack(colors_list, dim=0)
        render_b = torch.stack(render_list, dim=0) if len(render_list) > 0 else None

        if do_raster and render_ok_all and len(render_list) == b and render_b is not None:
            return GaussianInitPack(
                means=means_b,
                colors=colors_b,
                render_rgb=render_b,
                rasterized=True,
                raster_error=None,
            )
        return GaussianInitPack(
            means=means_b,
            colors=colors_b,
            render_rgb=None,
            rasterized=False,
            raster_error=raster_error,
        )
