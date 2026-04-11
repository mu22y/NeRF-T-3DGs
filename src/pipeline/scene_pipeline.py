"""端到端占位流水线：深度 → NeRF → 跨视角 Transformer →（可选 SD）→ 3DGS 初值。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
import yaml

from src.data.input_preprocess import InputStage
from src.utils.camera_geometry import pinhole_rays_world
from src.models import (
    CrossViewTransformerFusion,
    DepthTransformerBackbone,
    GaussianSplatBridge,
    NeRFSceneRepresentation,
    StableDiffusionEnhancer,
)


@dataclass
class PipelineConfig:
    image_size: tuple[int, int]
    pipeline_flags: dict[str, bool]
    device: str
    rgb_normalize: str = "imagenet"
    global_tx_downsample: int = 1
    gsplat: dict[str, Any] = field(default_factory=dict)
    camera: dict[str, Any] = field(default_factory=dict)
    stable_diffusion: dict[str, Any] = field(default_factory=dict)
    depth_pretrained: bool = True
    nerf: dict[str, Any] = field(default_factory=dict)
    global_tx: dict[str, Any] = field(default_factory=dict)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class SceneReconstructionPipeline(torch.nn.Module):
    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h, w = cfg.image_size
        self.input_stage = InputStage(image_size=(h, w), rgb_normalize=cfg.rgb_normalize)
        self.depth_net = DepthTransformerBackbone(out_size=(h, w), pretrained=cfg.depth_pretrained)
        nerf_cfg = dict(cfg.nerf or {})
        self.nerf = NeRFSceneRepresentation(
            hidden_dim=int(nerf_cfg.get("hidden_dim", 192)),
            num_hidden_layers=int(nerf_cfg.get("num_hidden_layers", 4)),
            num_samples=int(nerf_cfg.get("num_samples", 40)),
            near=float(nerf_cfg.get("near", 0.1)),
            far=float(nerf_cfg.get("far", 4.0)),
            prior_half_range=float(nerf_cfg.get("prior_half_range", 0.65)),
            pe_pos_freqs=int(nerf_cfg.get("pe_pos_freqs", 10)),
            pe_dir_freqs=int(nerf_cfg.get("pe_dir_freqs", 6)),
            hierarchical_sampling=bool(nerf_cfg.get("hierarchical_sampling", True)),
            view_dependent_rgb=bool(nerf_cfg.get("view_dependent_rgb", True)),
        )
        gtx = dict(cfg.global_tx or {})
        dim = int(gtx.get("dim", 256))
        self.global_tx = CrossViewTransformerFusion(
            dim=dim,
            num_heads=int(gtx.get("num_heads", 8)),
            num_layers=int(gtx.get("num_layers", 3)),
            dropout=float(gtx.get("dropout", 0.05)),
            max_views=int(gtx.get("max_views", 16)),
            use_local_conv=bool(gtx.get("use_local_conv", True)),
            use_deep_local_stem=bool(gtx.get("use_deep_local_stem", True)),
            residual_scale_init=float(gtx.get("residual_scale_init", 0.25)),
        )
        self.sd_enhance = StableDiffusionEnhancer(
            enabled=cfg.pipeline_flags.get("stable_diffusion_enhance", False),
            **cfg.stable_diffusion,
        )
        g = cfg.gsplat
        self.gs_bridge = GaussianSplatBridge(
            num_points=int(g.get("num_points", 8192)),
            rasterize=bool(g.get("rasterize", True)),
            fov_deg=float(g.get("fov_deg", 60.0)),
            min_depth=float(g.get("min_depth", 1e-3)),
            base_scale=float(g.get("base_scale", 0.02)),
        )

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        *,
        image_size_override: tuple[int, int] | None = None,
        pipeline_flag_overrides: dict[str, bool] | None = None,
    ) -> SceneReconstructionPipeline:
        raw = load_yaml_config(yaml_path)
        data = raw.get("data", {})
        pipe = dict(raw.get("pipeline", {}))
        if pipeline_flag_overrides:
            pipe.update(pipeline_flag_overrides)
        train = raw.get("train", {})
        size = data.get("image_size", [224, 304])
        if image_size_override is not None:
            h0, w0 = int(image_size_override[0]), int(image_size_override[1])
            size = [h0, w0]
        cfg = PipelineConfig(
            image_size=(int(size[0]), int(size[1])),
            pipeline_flags=pipe,
            device=str(train.get("device", "cuda")),
            rgb_normalize=str(data.get("rgb_normalize", "imagenet")),
            global_tx_downsample=int(raw.get("global_tx_downsample", 1)),
            gsplat=dict(raw.get("gsplat") or {}),
            camera=dict(raw.get("camera") or {}),
            stable_diffusion=dict(raw.get("stable_diffusion") or {}),
            depth_pretrained=bool(raw.get("depth_pretrained", True)),
            nerf=dict(raw.get("nerf") or {}),
            global_tx=dict(raw.get("global_tx") or {}),
        )
        return cls(cfg)

    @staticmethod
    def _build_pinhole_rays(
        b: int,
        h: int,
        w: int,
        fov_deg: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        返回 rays_o, rays_d：
        - rays_o: (B, H*W, 3) 相机中心（全零）
        - rays_d: (B, H*W, 3) 每像素射线方向（归一化）
        假设相机坐标系：+Z 朝前，x 右，y 下。
        """
        # 像素中心坐标网格
        ys, xs = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        cx = (float(w) - 1.0) * 0.5
        cy = (float(h) - 1.0) * 0.5
        fov = float(fov_deg) * 3.141592653589793 / 180.0
        fx = 0.5 * float(w) / torch.tan(torch.tensor(0.5 * fov, device=device))
        fy = fx

        x = (xs - cx) / fx
        y = (ys - cy) / fy
        z = torch.ones_like(x)
        dirs = torch.stack([x, y, z], dim=-1)  # (H,W,3)
        dirs = F.normalize(dirs, dim=-1).view(1, h * w, 3).expand(b, h * w, 3).contiguous()
        origins = torch.zeros((b, h * w, 3), device=device)
        return origins, dirs

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        export_dir: Optional[str | Path] = None,
        export_prefix: str = "scene",
    ) -> dict[str, Any]:
        device = torch.device(self.cfg.device if torch.cuda.is_available() else "cpu")
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch = self.input_stage(batch)
        rgb = batch["rgb"]

        pred_depth = self.depth_net(rgb)
        b, _c, h, w = rgb.shape

        fov = float(self.cfg.camera.get("fov_deg", self.cfg.gsplat.get("fov_deg", 60.0)))
        use_multiview = bool(batch.get("use_multiview_nerf", False)) and "mv_c2w" in batch and "K" in batch

        if use_multiview:
            K = batch["K"]
            if K.dim() == 2:
                K = K.unsqueeze(0).expand(b, -1, -1)
            c2w0 = batch["mv_c2w"][:, 0]
            rays_o, rays_d = pinhole_rays_world(K, c2w0, h, w, device=device)
            dp = pred_depth.reshape(b, -1)
            nerf_out = self.nerf(rays_o, rays_d, depth_prior=dp)
        else:
            rays_o, rays_d = self._build_pinhole_rays(b=b, h=h, w=w, fov_deg=fov, device=device)
            dp = pred_depth.reshape(b, -1)
            nerf_out = self.nerf(rays_o, rays_d, depth_prior=dp)

        nerf_multiview_rgb: torch.Tensor | None = None
        nerf_multiview_depth: torch.Tensor | None = None
        if use_multiview:
            V = int(batch["mv_c2w"].shape[1])
            preds: list[torch.Tensor] = []
            pdeps: list[torch.Tensor] = []
            mv_dep = batch["mv_depth"]
            for vi in range(V):
                c2w_v = batch["mv_c2w"][:, vi]
                ro, rd = pinhole_rays_world(K, c2w_v, h, w, device=device)
                if vi == 0:
                    dp_v = pred_depth.reshape(b, -1)
                else:
                    dp_v = mv_dep[:, vi, 0].reshape(b, -1)
                out_v = self.nerf(ro, rd, depth_prior=dp_v)
                preds.append(out_v.rgb.view(b, 3, h, w))
                pdeps.append(out_v.depth.view(b, h, w))
            nerf_multiview_rgb = torch.stack(preds, dim=1)
            nerf_multiview_depth = torch.stack(pdeps, dim=1)

        # global transformer：对 (H*W) token 做下采样，避免注意力 O((HW)^2) 造成内存爆炸
        ds = max(int(self.cfg.global_tx_downsample), 1)
        if ds > 1:
            nerf_img = nerf_out.rgb.view(b, h, w, 3).permute(0, 3, 1, 2).contiguous()  # B,3,h,w
            nerf_ds = F.avg_pool2d(nerf_img, kernel_size=ds, stride=ds)  # B,3,h2,w2
            h2, w2 = nerf_ds.shape[-2], nerf_ds.shape[-1]
            nerfed_rgb = nerf_ds.permute(0, 2, 3, 1).reshape(b, 1, h2 * w2, 3)  # B,1,R2,3
            fused = self.global_tx(nerfed_rgb, spatial_hw=(h2, w2))
            fused_ds_img = fused.squeeze(1).view(b, h2, w2, 3).permute(0, 3, 1, 2).contiguous()  # B,3,h2,w2
            fused_flat = F.interpolate(fused_ds_img, size=(h, w), mode="bilinear", align_corners=False)
        else:
            nerfed_rgb = nerf_out.rgb.view(b, 1, h * w, 3)
            fused = self.global_tx(nerfed_rgb, spatial_hw=(h, w))
            fused_flat = fused.view(b, 3, h, w)

        enhanced = self.sd_enhance(fused_flat, depth_condition=pred_depth.unsqueeze(1))
        # 训练阶段可能不需要 3DGS（省显存/算力）；通过 pipeline_flags 控制
        do_gs = bool(self.cfg.pipeline_flags.get("gaussian_splat", True))
        if do_gs:
            gs = self.gs_bridge(enhanced, pred_depth.unsqueeze(1))
        else:
            gs = None

        out: dict[str, Any] = {
            "pred_depth": pred_depth,
            "nerf_rgb": nerf_out.rgb.view(b, 3, h, w),
            "nerf_depth": nerf_out.depth.view(b, h, w),
            "fused_rgb": fused_flat,
            "enhanced_rgb": enhanced,
            "fov_deg": fov,
            "nerf_multiview_rgb": nerf_multiview_rgb,
            "nerf_multiview_depth": nerf_multiview_depth,
            "gaussian_means": None if gs is None else gs.means,
            "gaussian_colors": None if gs is None else gs.colors,
            "gs_render_rgb": None if gs is None else gs.render_rgb,
            "gs_rasterized": torch.tensor(False, device=device) if gs is None else torch.tensor(gs.rasterized, device=device),
            "gs_raster_error": None if gs is None else gs.raster_error,
        }
        if export_dir is not None:
            from src.utils.scene_export import export_scene_artifacts

            export_scene_artifacts(out, Path(export_dir), prefix=export_prefix)
        return out
    

def build_pipeline_from_config_path(
    path: str | Path,
    *,
    image_size_override: tuple[int, int] | None = None,
    pipeline_flag_overrides: dict[str, bool] | None = None,
) -> SceneReconstructionPipeline:
    return SceneReconstructionPipeline.from_yaml(
        path,
        image_size_override=image_size_override,
        pipeline_flag_overrides=pipeline_flag_overrides,
    )
