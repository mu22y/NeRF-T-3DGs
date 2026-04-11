"""RGB → 深度：基于 timm ViT/Transformer 骨干的占位实现"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthTransformerBackbone(nn.Module):
    def __init__(
        self,
        backbone: str = "vit_base_patch16_224",
        pretrained: bool = True,
        out_size: tuple[int, int] = (224, 304),
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("请安装 timm: pip install timm") from e

        kwargs = dict(pretrained=pretrained, num_classes=0, global_pool="map")
        try:
            self.encoder = timm.create_model(backbone, dynamic_img_size=True, **kwargs)
        except TypeError:
            self.encoder = timm.create_model(backbone, **kwargs)
        feat_dim = self.encoder.num_features
        self.head = nn.Sequential(
            nn.Conv2d(feat_dim, 256, 1),
            nn.GELU(),
            nn.Conv2d(256, 1, 1),
        )
        self.out_h, self.out_w = out_size

    def _patch_hw(self) -> Tuple[int, int]:
        ps = self.encoder.patch_embed.patch_size
        if isinstance(ps, int):
            return ps, ps
        return int(ps[0]), int(ps[1]) if len(ps) > 1 else int(ps[0])

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # rgb: B,3,H,W
        _, _, H, W = rgb.shape
        ph, pw = self._patch_hw()
        gh, gw = H // ph, W // pw
        expected = gh * gw

        feat = self.encoder.forward_features(rgb)
        if feat.dim() == 4:
            pass
        elif feat.dim() == 3:
            b, n, c = feat.shape
            if n == expected + 1:
                tok = feat[:, 1:, :]
                feat = tok.transpose(1, 2).reshape(b, c, gh, gw)
            elif n == expected:
                feat = feat.transpose(1, 2).reshape(b, c, gh, gw)
            else:
                spatial = None
                for drop_cls in (True, False):
                    m = n - 1 if drop_cls else n
                    if m <= 0:
                        continue
                    s = int(round(math.sqrt(m)))
                    if s * s == m:
                        t = feat[:, 1:, :] if drop_cls else feat
                        spatial = t.transpose(1, 2).reshape(b, c, s, s)
                        break
                if spatial is None:
                    raise RuntimeError(
                        f"token 与 patch 网格不一致: n_tokens={n}, 期望 {expected} 或 {expected + 1}（含 cls）"
                    )
                feat = spatial
        else:
            raise RuntimeError(f"不支持的特征形状: {feat.shape}")
        logits = self.head(feat)
        depth = F.interpolate(logits, size=(self.out_h, self.out_w), mode="bilinear", align_corners=False)
        return depth.squeeze(1).clamp(min=1e-3)
