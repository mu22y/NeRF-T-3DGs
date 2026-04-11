"""NeRF 中间层：简化体渲染（适配低内存）。

特点：
- 视图相关颜色：σ 仅由位置编码决定，RGB 由位置隐向量 + 方向编码（NeRF 常用分解，减轻「烘焙视角」模糊）；
- 分层采样 + stratified；可选 depth_prior 区间。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NeRFOutputs:
    rgb: torch.Tensor
    depth: torch.Tensor
    extras: Optional[dict[str, Any]] = None


class PositionalEncoding(nn.Module):
    def __init__(self, num_freqs: int = 10, include_input: bool = True) -> None:
        super().__init__()
        self.num_freqs = int(num_freqs)
        self.include_input = bool(include_input)

        freqs = 2.0 ** torch.arange(self.num_freqs, dtype=torch.float32)
        self.register_buffer("_freqs", freqs, persistent=False)

    def out_dim(self, in_dim: int) -> int:
        base = in_dim if self.include_input else 0
        return base + in_dim * 2 * self.num_freqs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        parts = [x] if self.include_input else []
        xb = x.unsqueeze(-1) * self._freqs
        parts.append(torch.sin(xb).flatten(-2))
        parts.append(torch.cos(xb).flatten(-2))
        return torch.cat(parts, dim=-1)


class NeRFMLP(nn.Module):
    """σ(x)；RGB(x, d)，其中 x 为位置编码、d 为方向编码。"""

    def __init__(
        self,
        pos_dim: int,
        dir_dim: int,
        hidden_dim: int = 192,
        num_hidden_layers: int = 4,
        view_dependent_rgb: bool = True,
    ) -> None:
        super().__init__()
        self.view_dependent_rgb = bool(view_dependent_rgb)
        n_h = max(2, int(num_hidden_layers))

        if self.view_dependent_rgb:
            layers: list[nn.Module] = [nn.Linear(pos_dim, hidden_dim), nn.ReLU(inplace=True)]
            for _ in range(n_h - 1):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)])
            self.pos_net = nn.Sequential(*layers)
            self.sigma = nn.Linear(hidden_dim, 1)
            mid = max(64, hidden_dim // 2)
            self.rgb_head = nn.Sequential(
                nn.Linear(hidden_dim + dir_dim, mid),
                nn.ReLU(inplace=True),
                nn.Linear(mid, 3),
            )
        else:
            in_all = pos_dim + dir_dim
            layers = [nn.Linear(in_all, hidden_dim), nn.ReLU(inplace=True)]
            for _ in range(n_h - 1):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)])
            self.pos_net = nn.Sequential(*layers)
            self.sigma = nn.Linear(hidden_dim, 1)
            self.rgb_head = nn.Linear(hidden_dim, 3)

    def forward(self, pe_p: torch.Tensor, pe_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.view_dependent_rgb:
            h = self.pos_net(pe_p)
            sigma = F.softplus(self.sigma(h)).squeeze(-1)
            rgb = torch.sigmoid(self.rgb_head(torch.cat([h, pe_d], dim=-1)))
        else:
            h = self.pos_net(torch.cat([pe_p, pe_d], dim=-1))
            sigma = F.softplus(self.sigma(h)).squeeze(-1)
            rgb = torch.sigmoid(self.rgb_head(h))
        return sigma, rgb


class NeRFSceneRepresentation(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 192,
        num_hidden_layers: int = 4,
        num_samples: int = 40,
        near: float = 0.1,
        far: float = 4.0,
        prior_half_range: float = 0.65,
        pe_pos_freqs: int = 10,
        pe_dir_freqs: int = 6,
        hierarchical_sampling: bool = True,
        view_dependent_rgb: bool = True,
    ) -> None:
        super().__init__()
        self.num_samples = int(num_samples)
        self.near = float(near)
        self.far = float(far)
        self.prior_half_range = float(prior_half_range)
        self.hierarchical_sampling = bool(hierarchical_sampling)
        self.view_dependent_rgb = bool(view_dependent_rgb)

        self.pe_pos = PositionalEncoding(num_freqs=pe_pos_freqs, include_input=True)
        self.pe_dir = PositionalEncoding(num_freqs=pe_dir_freqs, include_input=True)

        pos_dim = self.pe_pos.out_dim(3)
        dir_dim = self.pe_dir.out_dim(3)
        self.mlp = NeRFMLP(
            pos_dim=pos_dim,
            dir_dim=dir_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            view_dependent_rgb=self.view_dependent_rgb,
        )

    @staticmethod
    def _stratified_t(lo: torch.Tensor, hi: torch.Tensor, n: int) -> torch.Tensor:
        b, r = lo.shape
        device, dtype = lo.device, lo.dtype
        span = (hi - lo).clamp(min=1e-6).unsqueeze(-1)
        grid = torch.linspace(0.0, 1.0, n + 1, device=device, dtype=dtype).view(1, 1, n + 1)
        edges = lo.unsqueeze(-1) + span * grid
        eps = torch.rand(b, r, n, device=device, dtype=dtype)
        return edges[:, :, :-1] + eps * (edges[:, :, 1:] - edges[:, :, :-1])

    def _sample_fine_t(self, t_coarse: torch.Tensor, weights: torch.Tensor, n_f: int) -> torch.Tensor:
        b, r, nc = t_coarse.shape
        br = b * r
        pw = weights.reshape(br, nc) + 1e-8
        pw = pw / pw.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(pw, n_f, replacement=True)
        tc_flat = t_coarse.reshape(br, nc)
        t_lo = torch.gather(tc_flat, 1, idx.clamp(max=nc - 1))
        idx_hi = (idx + 1).clamp(max=nc - 1)
        t_hi = torch.gather(tc_flat, 1, idx_hi)
        span = (t_hi - t_lo).clamp(min=1e-5)
        u = torch.rand(br, n_f, device=t_coarse.device, dtype=t_coarse.dtype)
        return (t_lo + u * span).view(b, r, n_f)

    def _integrate(self, t_vals: torch.Tensor, rays_o: torch.Tensor, rays_d: torch.Tensor) -> NeRFOutputs:
        device = t_vals.device
        b, r, s = t_vals.shape
        rays_d = F.normalize(rays_d, dim=-1)

        pts = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * t_vals.unsqueeze(-1)
        dirs = rays_d.unsqueeze(-2).expand_as(pts)

        pe_p = self.pe_pos(pts.reshape(-1, 3))
        pe_d = self.pe_dir(dirs.reshape(-1, 3))
        sigma, rgb = self.mlp(pe_p, pe_d)
        sigma = sigma.view(b, r, s)
        rgb = rgb.view(b, r, s, 3)

        deltas = t_vals[..., 1:] - t_vals[..., :-1]
        delta_last = torch.full((b, r, 1), 1e10, device=device, dtype=t_vals.dtype)
        deltas = torch.cat([deltas, delta_last], dim=-1)

        alpha = 1.0 - torch.exp(-sigma * deltas)
        trans = torch.cumprod(
            torch.cat([torch.ones((b, r, 1), device=device, dtype=t_vals.dtype), 1.0 - alpha + 1e-10], dim=-1),
            dim=-1,
        )[..., :-1]
        weights = alpha * trans

        rgb_out = torch.sum(weights.unsqueeze(-1) * rgb, dim=-2)
        depth_out = torch.sum(weights * t_vals, dim=-1)
        extras = {"t_vals": t_vals, "weights": weights, "sigma": sigma}
        return NeRFOutputs(rgb=rgb_out, depth=depth_out, extras=extras)

    def forward(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        depth_prior: Optional[torch.Tensor] = None,
    ) -> NeRFOutputs:
        device = rays_o.device
        b, r, _ = rays_o.shape
        rays_d = F.normalize(rays_d, dim=-1)
        S = self.num_samples

        if depth_prior is not None and depth_prior.shape == (b, r):
            center = depth_prior.clamp(min=self.near, max=self.far)
            lo = (center - self.prior_half_range).clamp(min=self.near)
            hi = (center + self.prior_half_range).clamp(max=self.far)
        else:
            lo = torch.full((b, r), self.near, device=device, dtype=rays_o.dtype)
            hi = torch.full((b, r), self.far, device=device, dtype=rays_o.dtype)

        use_hier = self.hierarchical_sampling and S >= 8
        if use_hier:
            n_c = max(4, S // 2)
            n_f = S - n_c
            t_c = self._stratified_t(lo, hi, n_c)
            t_c, _ = torch.sort(t_c, dim=-1)
            coarse = self._integrate(t_c, rays_o, rays_d)
            w = coarse.extras["weights"] if coarse.extras else None
            if w is None:
                t_all, _ = torch.sort(self._stratified_t(lo, hi, S), dim=-1)
                return self._integrate(t_all, rays_o, rays_d)
            t_f = self._sample_fine_t(t_c, w, n_f)
            t_all, _ = torch.sort(torch.cat([t_c, t_f], dim=-1), dim=-1)
            return self._integrate(t_all, rays_o, rays_d)

        t_vals = self._stratified_t(lo, hi, S)
        t_vals, _ = torch.sort(t_vals, dim=-1)
        return self._integrate(t_vals, rays_o, rays_d)
