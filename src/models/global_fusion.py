"""NeRF 渲染特征上的跨视角 Transformer：局部卷积 stem + 自注意力 + 残差修正。"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossViewTransformerFusion(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.05,
        max_views: int = 16,
        use_local_conv: bool = True,
        use_deep_local_stem: bool = True,
        residual_scale_init: float = 0.25,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.use_local_conv = bool(use_local_conv)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

        def _dw_pw() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(3, 3, kernel_size=3, padding=1, groups=3, bias=True),
                nn.GELU(),
                nn.Conv2d(3, 3, kernel_size=1, bias=True),
            )

        if self.use_local_conv:
            if use_deep_local_stem:
                self.local_stem = nn.Sequential(_dw_pw(), _dw_pw())
            else:
                self.local_stem = _dw_pw()
        else:
            self.local_stem = None

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers))
        self.proj_in = nn.Linear(3, dim)
        self.proj_out = nn.Linear(dim, 3)
        self.view_emb = nn.Embedding(int(max_views), dim)

    def forward(
        self,
        nerfed_rgbs: torch.Tensor,
        spatial_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """
        nerfed_rgbs: B, V, R, 3
        spatial_hw: 若 V==1 且 R==H*W，可先过 3x3 深度可分卷积（归纳局部性）。
        """
        b, v, r, c = nerfed_rgbs.shape
        if c != 3:
            raise ValueError(f"最后一维应为 RGB=3，当前 {c}")

        x_seq = nerfed_rgbs
        if self.local_stem is not None and spatial_hw is not None and v == 1:
            h, w = int(spatial_hw[0]), int(spatial_hw[1])
            if h * w == r:
                img = nerfed_rgbs.view(b, h, w, 3).permute(0, 3, 1, 2).contiguous()
                img = self.local_stem(img)
                x_seq = img.permute(0, 2, 3, 1).reshape(b, 1, r, 3)

        x_in = x_seq.reshape(b, v * r, 3)
        h = self.proj_in(x_in)

        if v > 1:
            vid = torch.arange(v, device=h.device, dtype=torch.long)
            ve = self.view_emb(vid).view(1, v, 1, -1).expand(b, -1, r, -1).reshape(b, v * r, -1)
            h = h + ve

        h = self.encoder(h)
        delta = self.proj_out(h)
        out = x_in + self.residual_scale * torch.tanh(delta)
        return out.clamp(0.0, 1.0).reshape(b, v, r, 3)
