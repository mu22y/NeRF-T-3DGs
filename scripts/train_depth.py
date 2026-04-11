"""NYU 上训练 / 微调深度网络（简化 L1，需配置好 data.nyu_root 与 labeled .mat）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import NYUDepthV2Dataset, build_input_stage_from_data_cfg
from src.models import DepthTransformerBackbone
from src.pipeline.scene_pipeline import load_yaml_config
import json
import time


def _resolve_under_project(path: str | Path, project_root: Path) -> Path:
    """相对路径一律相对项目根（3D_product），避免从 scripts/ 或 IDE 运行时 cwd 不对。"""
    p = Path(path)
    return p if p.is_absolute() else (project_root / p).resolve()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--save_path", type=str, default="", help="可选：保存深度网络权重的路径（默认写入 checkpoints/depth_latest.pt）。")
    p.add_argument("--save_each_epoch", action="store_true", help="是否每个 epoch 都保存一次（会多占一点磁盘）。")
    p.add_argument("--resume", action="store_true", help="从 checkpoint 续训（默认自动尝试 checkpoints/depth_latest.pt）。")
    p.add_argument("--resume_path", type=str, default="", help="可选：手动指定续训 checkpoint 路径。")
    p.add_argument("--no_auto_resume", action="store_true", help="禁用自动续训（即使存在 depth_latest.pt 也不加载）。")
    args = p.parse_args()
    raw = load_yaml_config(args.config)
    data_cfg = raw["data"]
    train_cfg = raw["train"]
    device = torch.device(train_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    size = data_cfg.get("image_size", [224, 304])
    h, w = int(size[0]), int(size[1])
    nyu_root = _resolve_under_project(data_cfg["nyu_root"], ROOT)
    mat_path_cfg = data_cfg.get("mat_path")
    mat_path = _resolve_under_project(mat_path_cfg, ROOT) if mat_path_cfg else None

    ds = NYUDepthV2Dataset(
        root=nyu_root,
        split=data_cfg.get("split", "train"),
        image_size=(h, w),
        mode="mat",
        mat_path=mat_path,
        eigen_split_dir=ROOT / "configs",
    )

    loader = DataLoader(
        ds,
        batch_size=int(train_cfg.get("batch_size", 4)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )

    input_stage = build_input_stage_from_data_cfg(data_cfg).to(device)
    model = DepthTransformerBackbone(out_size=(h, w)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    checkpoint_dir = ROOT / raw.get("paths", {}).get("checkpoint_dir", "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if args.save_path:
        save_path = Path(args.save_path)
        if not save_path.is_absolute():
            save_path = (ROOT / save_path).resolve()
    else:
        save_path = checkpoint_dir / "depth_latest.pt"

    best_mean_l1 = float("inf")
    start_epoch = 0

    # 续训逻辑：显式 --resume 或默认自动尝试 depth_latest.pt（除非 --no_auto_resume）
    should_resume = bool(args.resume) or (not args.no_auto_resume)
    resume_path: Path | None = None
    
    if should_resume:
        if args.resume_path:
            rp = Path(args.resume_path)
            resume_path = rp if rp.is_absolute() else (ROOT / rp).resolve()
        else:
            auto_latest = checkpoint_dir / "depth_latest.pt"
            resume_path = auto_latest if auto_latest.is_file() else None

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device)
        if "depth_net" in ckpt:
            model.load_state_dict(ckpt["depth_net"], strict=True)
        else:
            # 兼容更旧格式：直接就是 state_dict
            model.load_state_dict(ckpt, strict=True)
        if "optimizer" in ckpt:
            try:
                opt.load_state_dict(ckpt["optimizer"])
            except Exception:
                # 优化器状态加载失败不阻塞续训
                pass
        start_epoch = int(ckpt.get("epoch", -1)) + 1 if isinstance(ckpt, dict) else 0
        if isinstance(ckpt, dict) and "best_mean_l1" in ckpt:
            best_mean_l1 = float(ckpt["best_mean_l1"])
        print(f"[resume] loaded: {resume_path}")
        print(f"[resume] start_epoch={start_epoch} best_mean_l1={best_mean_l1:.6f}")

    for epoch in range(start_epoch, start_epoch + args.epochs):
        running = 0.0
        n = 0
        for batch in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            batch = input_stage(batch)
            rgb = batch["rgb"]
            dep = batch["depth"].squeeze(1)
            mask = batch["depth_valid_mask"].squeeze(1)
            pred = model(rgb)
            denom = mask.float().sum().clamp(min=1.0)
            loss = (F.l1_loss(pred, dep, reduction="none") * mask.float()).sum() / denom
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += float(loss.item())
            n += 1
        mean_l1 = running / max(n, 1)
        print(f"epoch {epoch} mean_l1 {mean_l1:.4f}")

        # 训练记录（语义先验）：每个 epoch 追加写入
        hist_path = checkpoint_dir / "depth_train_history.jsonl"
        record = {
            "epoch": int(epoch),
            "mean_l1": float(mean_l1),
            "time_s": float(time.time()),
        }
        with open(hist_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # 保存最优 checkpoint
        if mean_l1 < best_mean_l1:
            best_mean_l1 = mean_l1
            torch.save(
                {
                    "depth_net": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "epoch": int(epoch),
                    "best_mean_l1": float(best_mean_l1),
                },
                checkpoint_dir / "depth_best.pt",
            )

        if args.save_each_epoch:
            torch.save(
                {
                    "depth_net": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "epoch": int(epoch),
                    "best_mean_l1": float(best_mean_l1),
                },
                checkpoint_dir / f"depth_epoch_{epoch}.pt",
            )

    # 训练结束保存 latest
    torch.save(
        {
            "depth_net": model.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": int(start_epoch + args.epochs - 1),
            "best_mean_l1": float(best_mean_l1),
        },
        save_path,
    )

    # 写 summary，便于导出脚本自动选择 best/latest
    summary_path = checkpoint_dir / "depth_train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {"best_mean_l1": float(best_mean_l1), "latest_path": str(save_path)},
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
