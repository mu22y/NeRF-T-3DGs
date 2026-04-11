"""Stable Diffusion / ControlNet 增强（支持深度条件的 img2img）。

目标：把流水线里 `enhanced_rgb`（来自 NeRF/Transformer）做外观/细节增强，
并用 `depth_condition`（预测深度）作为 ControlNet 条件。
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class StableDiffusionEnhancer(nn.Module):
    def __init__(
        self,
        enabled: bool = False,
        base_model_id: str = "runwayml/stable-diffusion-v1-5",
        controlnet_depth_model_id: str = "lllyasviel/control_v11f1p_sd15_depth",
        prompt: str = "high quality, detailed, realistic",
        negative_prompt: str = "",
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        strength: float = 0.35,
        controlnet_conditioning_scale: float = 1.0,
        sd_resolution: int = 256,
        seed: int = 42,
        depth_invert: bool = False,
        use_fp16: bool = True,
        enable_attention_slicing: bool = True,
        hub_endpoint: str = "",
    ) -> None:
        super().__init__()
        self.enabled = enabled
        self.base_model_id = base_model_id
        self.controlnet_depth_model_id = controlnet_depth_model_id
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = float(guidance_scale)
        self.strength = float(strength)
        self.controlnet_conditioning_scale = float(controlnet_conditioning_scale)
        self.sd_resolution = int(sd_resolution)
        self.seed = int(seed)
        self.depth_invert = bool(depth_invert)
        self.use_fp16 = bool(use_fp16)
        self.enable_attention_slicing = bool(enable_attention_slicing)
        self.hub_endpoint = str(hub_endpoint or "").strip()

        self._pipe = None
        self._pipe_device = None
        self._pipe_dtype = None

    def _lazy_init(self, device: torch.device, dtype: torch.dtype) -> None:
        if self._pipe is not None:
            return

        if self.hub_endpoint:
            os.environ["HF_ENDPOINT"] = self.hub_endpoint.rstrip("/")

        try:
            from diffusers import (
                ControlNetModel,
                StableDiffusionControlNetImg2ImgPipeline,
                DPMSolverMultistepScheduler,
            )
        except ImportError as e:
            raise ImportError(
                "需要 diffusers 以启用 Stable Diffusion。请安装：pip install -r requirements-optional.txt"
            ) from e

        controlnet = ControlNetModel.from_pretrained(
            self.controlnet_depth_model_id,
            torch_dtype=dtype,
        )
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            self.base_model_id,
            controlnet=controlnet,
            safety_checker=None,
            torch_dtype=dtype,
        )

        # 内存友好设置
        if hasattr(pipe, "scheduler") and hasattr(DPMSolverMultistepScheduler, "from_config"):
            try:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            except Exception:
                pass

        if self.enable_attention_slicing and hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

        pipe = pipe.to(device)

        self._pipe = pipe
        self._pipe_device = device
        self._pipe_dtype = dtype

    def forward(self, rgb: torch.Tensor, depth_condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.enabled:
            return rgb

        if depth_condition is None:
            # 没有深度时退化为直接返回输入（避免无条件生成导致几何失真）
            return rgb

        if rgb.dim() != 4 or rgb.shape[1] != 3:
            raise ValueError(f"rgb 期望形状 (B,3,H,W)，实际 {tuple(rgb.shape)}")

        if depth_condition.dim() == 3:
            depth_condition = depth_condition.unsqueeze(1)
        if depth_condition.dim() != 4 or depth_condition.shape[1] != 1:
            raise ValueError(f"depth_condition 期望形状 (B,1,H,W)，实际 {tuple(depth_condition.shape)}")

        b, _, h, w = rgb.shape
        device = rgb.device
        dtype = torch.float16 if (self.use_fp16 and device.type == "cuda") else torch.float32

        self._lazy_init(device=device, dtype=dtype)
        assert self._pipe is not None
        pipe = self._pipe

        # 生成时为了省显存，默认 batch 逐张处理
        out_tensors: list[torch.Tensor] = []
        for bi in range(b):
            # rgb: (3,h,w) -> PIL
            rgb_i = rgb[bi].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            rgb_u8 = (rgb_i * 255.0).round().astype(np.uint8)

            # depth: (1,h,w) -> PIL (L)
            d_i = depth_condition[bi, 0].detach().float().cpu().numpy()
            d_min = float(np.nanmin(d_i))
            d_max = float(np.nanmax(d_i))
            if abs(d_max - d_min) < 1e-8:
                d_norm = np.zeros_like(d_i, dtype=np.float32)
            else:
                d_norm = (d_i - d_min) / (d_max - d_min)
            if self.depth_invert:
                d_norm = 1.0 - d_norm
            d_u8 = (d_norm * 255.0).round().astype(np.uint8)

            from PIL import Image

            init_img = Image.fromarray(rgb_u8).resize((self.sd_resolution, self.sd_resolution), Image.BILINEAR)
            control_img = Image.fromarray(d_u8, mode="L").resize(
                (self.sd_resolution, self.sd_resolution), Image.NEAREST
            )

            # seed：避免每张图完全一样
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed + bi)

            result = pipe(
                prompt=self.prompt,
                negative_prompt=self.negative_prompt,
                image=init_img,
                control_image=control_img,
                strength=self.strength,
                num_inference_steps=self.num_inference_steps,
                guidance_scale=self.guidance_scale,
                controlnet_conditioning_scale=self.controlnet_conditioning_scale,
                generator=gen,
            )
            img_out = result.images[0]  # PIL

            out_np = np.array(img_out).astype(np.float32) / 255.0  # (H,W,3)
            out_t = torch.from_numpy(out_np).to(device=device, dtype=rgb.dtype).permute(2, 0, 1).unsqueeze(0)

            # resize 回到输入尺寸，保证后续 3DGS 接口一致
            out_t = torch.nn.functional.interpolate(out_t, size=(h, w), mode="bilinear", align_corners=False)
            out_tensors.append(out_t.squeeze(0))

        return torch.stack(out_tensors, dim=0)
