"""将流水线输出落盘：3DGS 渲染图、深度图、点云 PLY（三维场景常用载体）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import math
import torch


def _ensure_dir(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)


def _save_chw01(img: torch.Tensor, path: Path) -> None:
    """img: (3, H, W) float 0~1"""
    from PIL import Image

    x = img.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    x = (x * 255.0).round().astype("uint8")
    Image.fromarray(x).save(path)


def _save_depth_gray(depth: torch.Tensor, path: Path) -> None:
    """depth: (H, W)"""
    from PIL import Image

    d = depth.detach().float().cpu()
    d = d - d.min()
    d = d / (d.max() + 1e-8)
    g = (d * 255.0).byte().numpy()
    Image.fromarray(g, mode="L").save(path)


def save_depth_mesh_obj(
    depth: torch.Tensor,
    out_path: Path,
    fov_deg: float,
    comment: str = "depth mesh (single-view)",
) -> None:
    """
    基于规则网格 depth 生成三角网格（OBJ）。
    CloudCompare 导入 OBJ 后可直接看到“面”，而不是只有点。
    """
    d = depth.detach().float().cpu()
    if d.dim() != 2:
        raise ValueError(f"depth mesh 期望 (H,W)，实际 {tuple(d.shape)}")

    h, w = d.shape
    valid = torch.isfinite(d) & (d > 0)
    if valid.sum() == 0:
        raise ValueError("depth mesh：没有有效深度值")

    # 截断极端值，减少“爆炸”三角形
    zmin = float(d[valid].quantile(0.05))
    zmax = float(d[valid].quantile(0.95))
    zmin = max(zmin, 1e-6)
    zmax = max(zmax, zmin + 1e-6)
    d = d.clamp(min=zmin, max=zmax)

    fov = float(fov_deg) * math.pi / 180.0
    fx = 0.5 * float(w) / math.tan(0.5 * fov)
    fy = fx
    cx = (float(w) - 1.0) * 0.5
    cy = (float(h) - 1.0) * 0.5

    lines: list[str] = [
        "g depth_mesh",
        f"# {comment}",
    ]

    # vertices（OBJ 使用 1-based index）
    for v in range(h):
        yy_scale = (v - cy) / fy
        for u in range(w):
            z = float(d[v, u])
            x = (u - cx) / fx * z
            yy = yy_scale * z
            lines.append(f"v {x:.6f} {yy:.6f} {z:.6f}")

    def idx(row: int, col: int) -> int:
        return row * w + col + 1

    # faces
    for v in range(h - 1):
        for u in range(w - 1):
            a = bool(valid[v, u].item())
            b = bool(valid[v, u + 1].item())
            c = bool(valid[v + 1, u].item())
            e = bool(valid[v + 1, u + 1].item())
            if not (a and b and c and e):
                continue
            lines.append(f"f {idx(v,u)} {idx(v,u+1)} {idx(v+1,u)}")
            lines.append(f"f {idx(v,u+1)} {idx(v+1,u+1)} {idx(v+1,u)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_point_cloud_ply(
    means: torch.Tensor,
    colors: torch.Tensor,
    path: Path,
    comment: str = "3D_product export",
) -> None:
    """
    means: (N, 3), colors: (N, 3) in [0, 1]
    ASCII PLY，可用 MeshLab、CloudCompare、Blender 等打开查看三维点云场景。
    """
    m = means.detach().float().cpu().numpy()
    c = colors.detach().float().cpu().clamp(0, 1).numpy()
    c = (c * 255.0).round().astype("uint8")
    n = m.shape[0]
    lines = [
        "ply",
        "format ascii 1.0",
        f"comment {comment}",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        for i in range(n):
            f.write(
                f"{m[i, 0]:.6f} {m[i, 1]:.6f} {m[i, 2]:.6f} "
                f"{int(c[i, 0])} {int(c[i, 1])} {int(c[i, 2])}\n"
            )


def export_scene_artifacts(
    pipeline_out: dict[str, Any],
    out_dir: str | Path,
    prefix: str = "scene",
) -> list[Path]:
    """
    根据 ``SceneReconstructionPipeline.forward`` 的返回字典导出文件：

    - ``{prefix}_gs_render.png``：3DGS（gsplat）光栅化结果（成功时）；否则跳过
    - ``{prefix}_depth.png``：预测深度可视化
    - ``{prefix}_enhanced.png``：进入 3DGS 前的 RGB 参考
    - ``{prefix}_pointcloud.ply``：高斯中心点云（相机坐标系下近似场景）
    - ``{prefix}_mesh.obj``：基于预测深度生成的三角网格（CloudCompare 可直接看到面）

    返回已写入文件路径列表。
    """
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)
    written: list[Path] = []

    pfx = prefix
    b0 = 0

    gs_rgb = pipeline_out.get("gs_render_rgb")
    if gs_rgb is not None and torch.is_tensor(gs_rgb):
        p = out_dir / f"{pfx}_gs_render.png"
        _save_chw01(gs_rgb[b0], p)
        written.append(p)

    if "pred_depth" in pipeline_out:
        p = out_dir / f"{pfx}_depth.png"
        _save_depth_gray(pipeline_out["pred_depth"][b0], p)
        written.append(p)

        fov = float(pipeline_out.get("fov_deg", 60.0))
        p_mesh = out_dir / f"{pfx}_mesh.obj"
        save_depth_mesh_obj(pipeline_out["pred_depth"][b0], p_mesh, fov_deg=fov)
        written.append(p_mesh)

    if "enhanced_rgb" in pipeline_out:
        p = out_dir / f"{pfx}_enhanced.png"
        _save_chw01(pipeline_out["enhanced_rgb"][b0], p)
        written.append(p)

    means = pipeline_out.get("gaussian_means")
    cols = pipeline_out.get("gaussian_colors")
    if means is not None and cols is not None and torch.is_tensor(means):
        p = out_dir / f"{pfx}_pointcloud.ply"
        save_point_cloud_ply(means[b0], cols[b0], p)
        written.append(p)

    manifest = out_dir / f"{pfx}_manifest.txt"
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("Exported files:\n")
        for x in written:
            f.write(f"  {x.resolve()}\n")
        f.write("\n说明：\n")
        f.write("- _gs_render.png：当前视角下的 3DGS 渲染图（二维图像）。\n")
        f.write("- _pointcloud.ply：三维点云；用 MeshLab / CloudCompare / Blender 打开即「三维场景」浏览。\n")
    written.append(manifest)

    return written
