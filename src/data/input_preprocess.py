"""输入后统一空间尺寸与 RGB 归一化（可与数据集固定尺寸叠加，兼容任意来源的 tensor 输入）。"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class InputStage(nn.Module):
    """
    在模型入口对 batch 做：
    - RGB 双线性缩放到固定 (H, W)；
    - 按配置做归一化（ImageNet 或保持 [0,1]）；
    - 若存在 depth / depth_valid_mask，用最近邻对齐到同一 (H, W)。
    """

    def __init__(
        self,
        image_size: tuple[int, int],
        rgb_normalize: str = "imagenet",
    ) -> None:
        super().__init__()
        self.image_size = (int(image_size[0]), int(image_size[1]))  # H, W
        self.rgb_normalize = rgb_normalize
        if rgb_normalize == "imagenet":
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        elif rgb_normalize not in ("none", "unit"):
            raise ValueError(f"未知 rgb_normalize: {rgb_normalize}，可选 none | unit | imagenet")

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = dict(batch)
        rgb = out["rgb"]
        if rgb.dim() != 4 or rgb.shape[1] != 3:
            raise ValueError(f"rgb 期望形状 Bx3xHxW，当前 {tuple(rgb.shape)}")

        target_hw = self.image_size
        if tuple(rgb.shape[-2:]) != target_hw:
            rgb = F.interpolate(rgb, size=target_hw, mode="bilinear", align_corners=False)

        if self.rgb_normalize == "imagenet":
            rgb = (rgb - self.mean) / self.std
        # none / unit：保持 ToTensor 后的 [0,1]

        out["rgb"] = rgb

        if "depth" in out:
            d = out["depth"]
            if d.dim() == 3:
                d = d.unsqueeze(1)
            if tuple(d.shape[-2:]) != target_hw:
                d = F.interpolate(d, size=target_hw, mode="nearest")
            out["depth"] = d

        if "depth_valid_mask" in out:
            m = out["depth_valid_mask"]
            if m.dim() == 3:
                m = m.unsqueeze(1)
            if tuple(m.shape[-2:]) != target_hw:
                m = F.interpolate(m.float(), size=target_hw, mode="nearest") > 0.5
            else:
                m = m > 0.5 if m.dtype != torch.bool else m
            out["depth_valid_mask"] = m

        # 多视图 NeRF：与 rgb 同一归一化与空间尺寸
        if "mv_rgb" in out:
            mv = out["mv_rgb"]
            if mv.dim() != 5:
                raise ValueError(f"mv_rgb 期望 BxVx3xHxW，当前 {tuple(mv.shape)}")
            b, v, c, h0, w0 = mv.shape
            if c != 3:
                raise ValueError(f"mv_rgb 通道数应为 3，当前 {c}")
            flat = mv.reshape(b * v, c, h0, w0)
            if tuple(flat.shape[-2:]) != target_hw:
                flat = F.interpolate(flat, size=target_hw, mode="bilinear", align_corners=False)
            if self.rgb_normalize == "imagenet":
                flat = (flat - self.mean) / self.std
            out["mv_rgb"] = flat.reshape(b, v, c, target_hw[0], target_hw[1])

        if "mv_depth" in out:
            md = out["mv_depth"]
            if md.dim() == 4:
                md = md.unsqueeze(2)
            if md.dim() != 5:
                raise ValueError(f"mv_depth 期望 BxVx1xHxW，当前 {tuple(md.shape)}")
            b, v, _one, h0, w0 = md.shape
            flat = md.reshape(b * v, 1, h0, w0)
            if tuple(flat.shape[-2:]) != target_hw:
                flat = F.interpolate(flat, size=target_hw, mode="nearest")
            out["mv_depth"] = flat.reshape(b, v, 1, target_hw[0], target_hw[1])

        if "mv_valid" in out:
            mv = out["mv_valid"]
            if mv.dim() == 4:
                mv = mv.unsqueeze(2)
            b, v, _one, h0, w0 = mv.shape
            flat = mv.float().reshape(b * v, 1, h0, w0)
            if tuple(flat.shape[-2:]) != target_hw:
                flat = F.interpolate(flat, size=target_hw, mode="nearest") > 0.5
            else:
                flat = flat > 0.5
            out["mv_valid"] = flat.reshape(b, v, 1, target_hw[0], target_hw[1]).to(torch.bool)

        return out


def build_input_stage_from_data_cfg(data_cfg: dict[str, Any]) -> InputStage:
    size = data_cfg.get("image_size", [224, 304])
    h, w = int(size[0]), int(size[1])
    norm = str(data_cfg.get("rgb_normalize", "imagenet"))
    return InputStage(image_size=(h, w), rgb_normalize=norm)
