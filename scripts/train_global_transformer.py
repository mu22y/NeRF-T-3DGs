"""端到端训练：深度网络 + NeRF + 全局 Transformer（global_tx）。

目标：
- 用 NYU Depth V2 的 GT 深度监督 `pred_depth`
- 用 GT RGB 监督 `fused_rgb`（global Transformer 输出）
- 可选：`--multiview_manifest` 或 yaml `multiview.manifest` 启用多视图真实位姿 NeRF（见 `MultiViewSceneDataset`）
- NeRF：`yaml nerf`（分层采样、MLP 宽度等）；`train.nerf_depth_weight` / `mv_nerf_depth_weight` 监督渲染深度；`train.head_lr_mult` 单独放大 NeRF+global_tx 学习率
- Global Tx：`yaml global_tx`（双段局部 stem、残差、`norm_first`、多视角 embedding）
- 画质：`nerf.view_dependent_rgb`；`train.perceptual_weight` / `nerf_perceptual_weight`（VGG 特征 L1）

设计：
- `gaussian_splat` 默认遵循 configs 里 `pipeline.gaussian_splat`（需 CUDA + 安装 gsplat 才真正光栅化）。
- 可用 `--no_gsplat` 强制关闭以省显存。
- `stable_diffusion_enhance` 遵循 yaml；可用 `--no_sd` 强制关闭。SD 分支内部 detach，不参与当前 loss 反传，但会显著增加耗时/显存。
- 每个 epoch 在仓库根目录追加 `training_history.jsonl`：`mean_loss`、`psnr_fused_rgb_db`（融合 RGB 相对 GT）、`rmse_depth_masked`（有效深度像素）。
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import MultiViewSceneDataset, NYUDepthV2Dataset
from src.pipeline.scene_pipeline import PipelineConfig, load_yaml_config
from src.models import DepthTransformerBackbone, CrossViewTransformerFusion
from src.models import NeRFSceneRepresentation
from src.pipeline.scene_pipeline import SceneReconstructionPipeline
import json
import time


def _resolve_under_project(path: str | Path, project_root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (project_root / p).resolve()


def _log_stage(msg: str) -> None:
    # 用 flush 保证在 Windows 控制台下实时可见
    print(msg, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rgb_weight", type=float, default=1.0)
    p.add_argument("--depth_weight", type=float, default=1.0)
    p.add_argument("--nerf_rgb_weight", type=float, default=0.2)
    p.add_argument("--image_size", type=int, nargs=2, default=None, help="可选：覆盖 yaml 里的 image_size（CPU 上建议调小，如 32 32）。")
    p.add_argument("--log_every", type=int, default=20, help="每隔多少个 batch 打印一次训练进度（包含 loss 和耗时）。")
    p.add_argument("--save_path", type=str, default="", help="可选：保存 global/NeRF 权重的路径（默认 checkpoints/global_latest.pt）。")
    p.add_argument(
        "--no_pretrained_depth",
        action="store_true",
        help="禁用 depth backbone 的预训练权重下载（可避免首次初始化卡住）。",
    )
    p.add_argument(
        "--resume",
        type=str,
        default="",
        help="从 checkpoint 恢复 depth_net / nerf / global_tx（若文件含 optimizer 则一并恢复）。",
    )
    p.add_argument(
        "--no_gsplat",
        action="store_true",
        help="训练时强制关闭 3DGS（gaussian_splat），忽略 yaml。",
    )
    p.add_argument(
        "--no_sd",
        action="store_true",
        help="训练时强制关闭 Stable Diffusion 增强（stable_diffusion_enhance），忽略 yaml。",
    )
    p.add_argument(
        "--multiview_manifest",
        type=str,
        default="",
        help="多视图 JSON manifest 路径（非空则使用真实内参/位姿训练 NeRF）；默认可由 yaml multiview.manifest 提供。",
    )
    p.add_argument(
        "--multiview_num_views",
        type=int,
        default=0,
        help="每样本采样视角数；0 表示使用 yaml multiview.num_views。",
    )
    p.add_argument(
        "--mv_nerf_weight",
        type=float,
        default=0.5,
        help="多视图 NeRF 光度损失权重（仅监督第 1..V-1 视角，避免与 nerf_rgb 重复惩罚参考视角）。",
    )
    p.add_argument(
        "--nerf_depth_weight",
        type=float,
        default=None,
        help="参考视角 NeRF 渲染深度与 GT 深度 L1；None 时用 yaml train.nerf_depth_weight（默认 0.15）。",
    )
    p.add_argument(
        "--mv_nerf_depth_weight",
        type=float,
        default=None,
        help="多视图下第 1..V-1 视角 NeRF 深度监督；None 时用 yaml train.mv_nerf_depth_weight（默认 0.15）。",
    )
    p.add_argument(
        "--head_lr_mult",
        type=float,
        default=None,
        help="NeRF + global_tx 相对 depth_net 的学习率倍率；None 时用 yaml train.head_lr_mult（默认 1.0）。",
    )
    p.add_argument(
        "--perceptual_weight",
        type=float,
        default=None,
        help="fused_rgb 的 VGG 感知损失权重；None 用 yaml train.perceptual_weight（默认 0.08，0 关闭）。",
    )
    p.add_argument(
        "--nerf_perceptual_weight",
        type=float,
        default=None,
        help="nerf_rgb 的 VGG 感知损失权重；None 用 yaml train.nerf_perceptual_weight（默认 0.03）。",
    )
    args = p.parse_args()

    t_global = time.time()
    _log_stage(
        f"[Stage] Parse args done. epochs={args.epochs} lr={args.lr} no_pretrained_depth={args.no_pretrained_depth} "
        f"resume={args.resume or '(none)'} no_gsplat={args.no_gsplat} no_sd={args.no_sd} "
        f"multiview_manifest={args.multiview_manifest or '(yaml)'} mv_nerf_weight={args.mv_nerf_weight}"
    )

    _log_stage(f"[Stage] Load yaml config: {args.config}")
    raw = load_yaml_config(args.config)
    _hub = str((raw.get("stable_diffusion") or {}).get("hub_endpoint", "")).strip()
    if _hub:
        os.environ["HF_ENDPOINT"] = _hub.rstrip("/")
        _log_stage(f"[Stage] HF_ENDPOINT={os.environ['HF_ENDPOINT']} (yaml stable_diffusion.hub_endpoint)")

    data_cfg = raw["data"]
    train_cfg = raw["train"]

    nerf_depth_w = float(
        args.nerf_depth_weight if args.nerf_depth_weight is not None else train_cfg.get("nerf_depth_weight", 0.15)
    )
    mv_nerf_depth_w = float(
        args.mv_nerf_depth_weight
        if args.mv_nerf_depth_weight is not None
        else train_cfg.get("mv_nerf_depth_weight", 0.15)
    )
    head_lr_mult = float(
        args.head_lr_mult if args.head_lr_mult is not None else train_cfg.get("head_lr_mult", 1.0)
    )
    perc_w = float(
        args.perceptual_weight if args.perceptual_weight is not None else train_cfg.get("perceptual_weight", 0.08)
    )
    nerf_perc_w = float(
        args.nerf_perceptual_weight
        if args.nerf_perceptual_weight is not None
        else train_cfg.get("nerf_perceptual_weight", 0.03)
    )

    device = torch.device(train_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    _log_stage(f"[Stage] Device selected: {device}")
    _log_stage(
        f"[Stage] Loss weights: nerf_depth_weight={nerf_depth_w} mv_nerf_depth_weight={mv_nerf_depth_w} "
        f"head_lr_mult={head_lr_mult} perceptual_weight={perc_w} nerf_perceptual_weight={nerf_perc_w}"
    )

    size = data_cfg.get("image_size", [32, 32])
    if args.image_size is not None:
        h, w = int(args.image_size[0]), int(args.image_size[1])
    else:
        h, w = int(size[0]), int(size[1])
    _vit_patch = 16
    if h % _vit_patch != 0 or w % _vit_patch != 0:
        h0 = (h // _vit_patch) * _vit_patch
        h1 = h0 + _vit_patch
        w0 = (w // _vit_patch) * _vit_patch
        w1 = w0 + _vit_patch
        raise ValueError(
            f"image_size=({h},{w}) 无法被 ViT patch_size={_vit_patch} 整除。"
            f"请改 yaml 或 --image_size，例如 ({h0},{w0}) 或 ({h1},{w1})。"
        )
    mv_cfg = raw.get("multiview") or {}
    manifest_str = (args.multiview_manifest or str(mv_cfg.get("manifest", "") or "")).strip()
    use_multiview = bool(manifest_str)
    num_mv = int(args.multiview_num_views or int(mv_cfg.get("num_views", 4)))

    if use_multiview:
        manifest_path = _resolve_under_project(manifest_str, ROOT)
        _log_stage(f"[Stage] Data: image_size=({h},{w}) MULTIVIEW manifest={manifest_path} num_views={num_mv}")
    else:
        nyu_root = _resolve_under_project(data_cfg["nyu_root"], ROOT)
        mat_path_cfg = data_cfg.get("mat_path")
        mat_path = _resolve_under_project(mat_path_cfg, ROOT) if mat_path_cfg else None
        _log_stage(f"[Stage] Data: image_size=({h},{w}) nyu_root={nyu_root} mat_path={mat_path}")

    t0 = time.time()
    _log_stage("[Stage] Init dataset ...")
    if use_multiview:
        ds = MultiViewSceneDataset(
            manifest_path,
            image_size=(h, w),
            num_views=num_mv,
            split=data_cfg.get("split", "train"),
        )
    else:
        ds = NYUDepthV2Dataset(
            root=nyu_root,
            split=data_cfg.get("split", "train"),
            image_size=(h, w),
            mode="mat",
            mat_path=mat_path,
            eigen_split_dir=ROOT / "configs",
        )
    _log_stage(f"[Stage] Dataset ready. len={len(ds)} init_time_s={time.time() - t0:.3f}")

    t0 = time.time()
    _log_stage("[Stage] Init DataLoader ...")
    loader = DataLoader(
        ds,
        batch_size=int(train_cfg.get("batch_size", 1)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )
    _log_stage(
        f"[Stage] DataLoader ready. batch_size={int(train_cfg.get('batch_size', 1))} num_workers={int(train_cfg.get('num_workers', 0))} init_time_s={time.time()-t0:.3f}"
    )

    # 构造 pipeline：SD / 3DGS 由 yaml 控制，可用 --no_sd / --no_gsplat 强制关闭
    pipe_flags = dict(raw.get("pipeline", {}))
    if args.no_sd:
        pipe_flags["stable_diffusion_enhance"] = False
    if args.no_gsplat:
        pipe_flags["gaussian_splat"] = False
    _log_stage(
        f"[Stage] pipeline stable_diffusion_enhance={pipe_flags.get('stable_diffusion_enhance', False)} "
        f"gaussian_splat={pipe_flags.get('gaussian_splat', False)}"
    )

    _log_stage("[Stage] Init pipeline ...")
    t0 = time.time()
    pipe = SceneReconstructionPipeline(
        PipelineConfig(
            image_size=(h, w),
            pipeline_flags=pipe_flags,
            device=str(device),
            rgb_normalize=str(data_cfg.get("rgb_normalize", "imagenet")),
            global_tx_downsample=int(raw.get("global_tx_downsample", 4)),
            gsplat=dict(raw.get("gsplat") or {}),
            camera=dict(raw.get("camera") or {}),
            stable_diffusion=dict(raw.get("stable_diffusion") or {}),
            depth_pretrained=bool(raw.get("depth_pretrained", True)) and not args.no_pretrained_depth,
            nerf=dict(raw.get("nerf") or {}),
            global_tx=dict(raw.get("global_tx") or {}),
        )
    ).to(device)
    _log_stage(f"[Stage] Pipeline ready. init_time_s={time.time() - t0:.3f}")

    vgg_perc = None
    if perc_w > 0 or nerf_perc_w > 0:
        from src.models.perceptual_loss import VGGPerceptualLoss

        t_v = time.time()
        vgg_perc = VGGPerceptualLoss().to(device)
        vgg_perc.eval()
        _log_stage(f"[Stage] VGG perceptual loss ready. init_time_s={time.time() - t_v:.3f}")

    pipe.train()
    opt = torch.optim.AdamW(
        [
            {"params": pipe.depth_net.parameters(), "lr": args.lr},
            {
                "params": list(pipe.nerf.parameters()) + list(pipe.global_tx.parameters()),
                "lr": args.lr * head_lr_mult,
            },
        ],
    )

    checkpoint_dir = ROOT / raw.get("paths", {}).get("checkpoint_dir", "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_mean_loss = float("inf")
    global_epoch_base = 0

    if args.resume:
        ckpt_path = _resolve_under_project(args.resume, ROOT)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"--resume 文件不存在: {ckpt_path}")
        _log_stage(f"[Stage] Load checkpoint: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=device)
        if "depth_net" in ckpt:
            pipe.depth_net.load_state_dict(ckpt["depth_net"])
        if "nerf" in ckpt:
            pipe.nerf.load_state_dict(ckpt["nerf"])
        if "global_tx" in ckpt:
            pipe.global_tx.load_state_dict(ckpt["global_tx"])
        if "optimizer" in ckpt:
            try:
                opt.load_state_dict(ckpt["optimizer"])
                _log_stage("[Stage] Optimizer state restored.")
            except Exception as e:
                _log_stage(f"[Stage] Warning: optimizer not loaded ({e}); training with fresh AdamW state.")
        else:
            _log_stage("[Stage] Checkpoint has no optimizer; using fresh AdamW state.")
        best_mean_loss = float(ckpt.get("best_mean_loss", float("inf")))
        global_epoch_base = int(ckpt.get("global_epoch", -1)) + 1
        if best_mean_loss < float("inf"):
            _log_stage(f"[Stage] Restored best_mean_loss={best_mean_loss:.6f} (only better epochs update global_best.pt)")
        if global_epoch_base > 0:
            _log_stage(f"[Stage] Next global_epoch will start at {global_epoch_base} (continuing from checkpoint)")
        if best_mean_loss == float("inf"):
            summary_path_try = checkpoint_dir / "global_train_summary.json"
            if summary_path_try.is_file():
                try:
                    with open(summary_path_try, encoding="utf-8") as sf:
                        s = json.load(sf)
                    if isinstance(s.get("best_mean_loss"), (int, float)):
                        best_mean_loss = float(s["best_mean_loss"])
                        _log_stage(f"[Stage] Restored best_mean_loss from global_train_summary.json: {best_mean_loss:.6f}")
                except (json.JSONDecodeError, OSError, TypeError):
                    pass

    if args.save_path:
        save_path = Path(args.save_path)
        if not save_path.is_absolute():
            save_path = (ROOT / save_path).resolve()
    else:
        save_path = checkpoint_dir / "global_latest.pt"

    train_log_path = ROOT / "training_history.jsonl"
    _log_stage(f"[Stage] Start training. total_epochs={args.epochs} global_time_s={time.time() - t_global:.3f}")
    _log_stage(f"[Stage] Per-epoch log (loss + PSNR / depth RMSE): {train_log_path}")
    for epoch in range(args.epochs):
        global_epoch = global_epoch_base + epoch
        _log_stage(f"[Stage] Epoch {epoch} (global_epoch={global_epoch}) start ...")
        running = 0.0
        n = 0
        rgb_sse = 0.0
        rgb_pix = 0
        depth_sse = 0.0
        depth_pix = 0.0
        first = True
        for batch in loader:
            # GT：都来自 Dataset 的 [0,1] / 深度原尺度（InputStage 在 forward 内部做归一化）
            if first:
                _log_stage("[Stage] First batch loaded. moving to device + forward ...")
                first = False
            rgb_gt = batch["rgb"].to(device)  # (B,3,H,W) in [0,1]
            dep_gt = batch["depth"].squeeze(1).to(device)  # (B,H,W)
            mask = batch["depth_valid_mask"].squeeze(1).to(device)  # bool
            if use_multiview:
                batch["use_multiview_nerf"] = True
                mv_rgb_gt = batch["mv_rgb"].to(device)

            if n == 0:
                _log_stage("[Stage] Calling pipe(batch) ...")
            t_batch = time.time()
            out = pipe(batch)
            if n == 0:
                _log_stage("[Stage] pipe(batch) done.")

            pred_depth = out["pred_depth"]  # (B,H,W)
            fused_rgb = out["fused_rgb"]  # (B,3,H,W) in [0,1]
            nerf_rgb = out["nerf_rgb"]  # (B,3,H,W) in [0,1]

            # Depth loss
            denom = mask.float().sum().clamp(min=1.0)
            depth_loss = (F.l1_loss(pred_depth, dep_gt, reduction="none") * mask.float()).sum() / denom

            # RGB losses
            rgb_loss = F.l1_loss(fused_rgb, rgb_gt)
            nerf_rgb_loss = F.l1_loss(nerf_rgb, rgb_gt)

            mv_nerf_loss = torch.tensor(0.0, device=device)
            if use_multiview and out.get("nerf_multiview_rgb") is not None:
                pred_mv = out["nerf_multiview_rgb"]
                if pred_mv.shape[1] > 1:
                    mv_nerf_loss = F.l1_loss(pred_mv[:, 1:], mv_rgb_gt[:, 1:])

            nerf_depth_loss = torch.tensor(0.0, device=device)
            if nerf_depth_w > 0 and out.get("nerf_depth") is not None:
                nerf_depth_loss = (F.l1_loss(out["nerf_depth"], dep_gt, reduction="none") * mask.float()).sum() / denom

            mv_nerf_depth_loss = torch.tensor(0.0, device=device)
            if (
                use_multiview
                and mv_nerf_depth_w > 0
                and out.get("nerf_multiview_depth") is not None
                and out["nerf_multiview_depth"].shape[1] > 1
            ):
                pdep = out["nerf_multiview_depth"][:, 1:]
                gdep = batch["mv_depth"][:, 1:, 0]
                mvb = batch["mv_valid"][:, 1:, 0].float()
                mv_nerf_depth_loss = (F.l1_loss(pdep, gdep, reduction="none") * mvb).sum() / mvb.sum().clamp(min=1.0)

            perc_loss = torch.tensor(0.0, device=device)
            if vgg_perc is not None:
                if perc_w > 0:
                    perc_loss = perc_loss + perc_w * vgg_perc(fused_rgb, rgb_gt)
                if nerf_perc_w > 0:
                    perc_loss = perc_loss + nerf_perc_w * vgg_perc(nerf_rgb, rgb_gt)

            loss = (
                args.depth_weight * depth_loss
                + args.rgb_weight * rgb_loss
                + args.nerf_rgb_weight * nerf_rgb_loss
                + args.mv_nerf_weight * mv_nerf_loss
                + nerf_depth_w * nerf_depth_loss
                + mv_nerf_depth_w * mv_nerf_depth_loss
                + perc_loss
            )

            opt.zero_grad()
            loss.backward()
            opt.step()

            running += float(loss.item())
            with torch.no_grad():
                rgb_err = (fused_rgb - rgb_gt) ** 2
                rgb_sse += float(rgb_err.sum().item())
                rgb_pix += int(rgb_err.numel())
                d_err = (pred_depth - dep_gt) ** 2 * mask.float()
                depth_sse += float(d_err.sum().item())
                depth_pix += float(mask.float().sum().item())
            if (n % max(int(args.log_every), 1) == 0) or (n == 0):
                _log_stage(
                    f"[Stage] global_epoch={global_epoch} batch {n} loss={float(loss.item()):.6f} batch_time_s={time.time()-t_batch:.3f}"
                )
            n += 1

        mean_loss = running / max(n, 1)
        mse_rgb = rgb_sse / max(rgb_pix, 1)
        psnr_fused_rgb = (
            10.0 * math.log10(1.0 / mse_rgb) if mse_rgb > 1e-12 else float("inf")
        )
        rmse_depth = math.sqrt(depth_sse / max(depth_pix, 1.0))
        _log_stage(
            f"[Stage] Epoch {epoch} (global_epoch={global_epoch}) done. mean_loss={mean_loss:.6f} "
            f"psnr_fused_rgb={psnr_fused_rgb:.4f} dB rmse_depth={rmse_depth:.6f} batches={n}"
        )

        # 项目根目录训练记录：每 epoch 一行 JSON（loss + 两项评估指标）
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "global_epoch": int(global_epoch),
            "local_epoch": int(epoch),
            "mean_loss": float(mean_loss),
            "psnr_fused_rgb_db": float(psnr_fused_rgb) if math.isfinite(psnr_fused_rgb) else None,
            "rmse_depth_masked": float(rmse_depth),
            "num_batches": int(n),
            "config": str(Path(args.config).resolve()),
        }
        with open(train_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # 保存最优 checkpoint（先验）：仅当本 epoch 优于历史 best_mean_loss
        if mean_loss < best_mean_loss:
            best_mean_loss = mean_loss
            torch.save(
                {
                    "depth_net": pipe.depth_net.state_dict(),
                    "nerf": pipe.nerf.state_dict(),
                    "global_tx": pipe.global_tx.state_dict(),
                    "optimizer": opt.state_dict(),
                    "best_mean_loss": best_mean_loss,
                    "global_epoch": global_epoch,
                },
                checkpoint_dir / "global_best.pt",
            )
            _log_stage(
                f"[Stage] New best mean_loss={best_mean_loss:.6f} -> saved global_best.pt (global_epoch={global_epoch})"
            )
        else:
            _log_stage(
                f"[Stage] Best unchanged. best_mean_loss={best_mean_loss:.6f} (global_epoch={global_epoch})"
            )

        # 每个 epoch 都更新 latest，避免长训练中断时丢失最近进度
        torch.save(
            {
                "depth_net": pipe.depth_net.state_dict(),
                "nerf": pipe.nerf.state_dict(),
                "global_tx": pipe.global_tx.state_dict(),
                "optimizer": opt.state_dict(),
                "best_mean_loss": best_mean_loss,
                "global_epoch": global_epoch,
            },
            save_path,
        )
        _log_stage(f"[Stage] Saved latest checkpoint -> {save_path} (global_epoch={global_epoch})")

    _log_stage("[Stage] Training finished.")
    last_global_epoch = global_epoch_base + args.epochs - 1

    # summary：便于导出脚本自动选择 best/latest
    summary_path = checkpoint_dir / "global_train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_mean_loss": float(best_mean_loss),
                "latest_path": str(save_path),
                "last_global_epoch": int(last_global_epoch),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()

