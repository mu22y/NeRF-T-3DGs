"""轻量 VGG 感知损失：提升 fused / NeRF RGB 与 GT 的纹理一致性（ImageNet 预训练特征 L1）。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VGGPerceptualLoss(nn.Module):
    """冻结 VGG16 前若干层，对 [0,1] RGB 做 ImageNet 归一化后算特征 L1。"""

    def __init__(self, feature_depth: int = 16, min_spatial: int = 32) -> None:
        super().__init__()
        self.min_spatial = int(min_spatial)
        try:
            from torchvision.models import VGG16_Weights, vgg16

            net = vgg16(weights=VGG16_Weights.DEFAULT)
        except Exception:
            try:
                from torchvision.models import vgg16

                net = vgg16(weights="DEFAULT")
            except Exception:
                from torchvision.models import vgg16

                net = vgg16(pretrained=True)
        self.features = nn.Sequential(*list(net.features.children())[: int(feature_depth)])
        for p in self.features.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm01(self, x: torch.Tensor) -> torch.Tensor:
        m = self.mean.to(dtype=x.dtype, device=x.device)
        s = self.std.to(dtype=x.dtype, device=x.device)
        return (x - m) / s

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """pred, target: (B,3,H,W)，数值约在 [0,1]。"""
        _, _, h, w = pred.shape
        m = min(h, w)
        if m < self.min_spatial:
            scale = float(self.min_spatial) / float(m)
            nh = max(int(round(h * scale)), self.min_spatial)
            nw = max(int(round(w * scale)), self.min_spatial)
            pred = F.interpolate(pred, size=(nh, nw), mode="bilinear", align_corners=False)
            target = F.interpolate(target, size=(nh, nw), mode="bilinear", align_corners=False)
        with torch.no_grad():
            ft = self.features(self._norm01(target.detach()))
        fp = self.features(self._norm01(pred))
        return F.l1_loss(fp, ft)
