# 3D_product — 说明文档（扩展版）

本文件在 `README.md` 基础上，补充**技术路线、配置与流水线字段、gsplat 行为、论文表述**等，便于开题与实现对照。

---

## 一、总体目标

输入 **RGB**，经 **统一尺寸与归一化（InputStage）**，再经 **Transformer 深度**，以 **NeRF 为必选中间层**，再 **跨视角 Transformer**、可选 **Stable Diffusion**，最后经 **3D Gaussian Splatting（本仓库已集成 gsplat 可微光栅化，可选）** 得到渲染结果。数据集：**NYU Depth V2**。

---

## 二、推荐数据流（含输入预处理与 3DGS）

```mermaid
flowchart TB
  RGB[NYU RGB]
  IN[InputStage\n尺寸 + 归一化]
  T1[Transformer 深度]
  Pose[相机内参 + 位姿]
  NeRF[NeRF 中间层\n占位 / 可换真实体渲染]
  Rend[多视角渲染\n论文级扩展]
  T2[跨视角 Transformer]
  SD[Stable Diffusion\n可选]
  GS[GaussianSplatBridge\ngsplat.rasterization\n或占位]

  RGB --> IN
  IN --> T1
  RGB --> Pose
  T1 --> NeRF
  Pose --> NeRF
  NeRF --> Rend
  Rend --> T2
  T2 --> SD
  SD --> GS
```

（实现上 **`GS` 的输入**为 **`enhanced_rgb`** 与 **`pred_depth`**：`pred_depth` 来自深度分支，`enhanced_rgb` 经 NeRF → 全局 Transformer →（可选）SD。）

说明：当前代码中 **`GaussianSplatBridge` 的输入**为 **增强后 RGB** 与 **预测深度**（`enhanced_rgb`、`pred_depth`），在 CUDA + gsplat 可用时由深度 **反投影** 得到高斯中心并光栅化；**并非**上图里独立的「NeRF→Init」分支实现，论文叙述时可写「深度/NeRF 指导 3DGS 初值」并与实现逐步对齐。

### 输入预处理（`InputStage`）

- 实现：`src/data/input_preprocess.py`。  
- 调用点：`SceneReconstructionPipeline.forward` 起始；`train_depth.py` 通过 `build_input_stage_from_data_cfg` 使用同一 `data` 配置。  
- 字段：`data.image_size`、`data.rgb_normalize`。

### gsplat 集成（`GaussianSplatBridge`）

- 实现：`src/models/gaussian_splat.py`。  
- 条件：**已安装 gsplat、`torch.cuda.is_available()`、`gsplat.rasterize: true`**。  
- 做法：在图像平面 **随机采样** `num_points` 个像素，用 **`fov_deg` 针孔内参** 将 `pred_depth` 反投影为 3D **`means`**，颜色取自 **增强 RGB**；各向同性 **`base_scale`**、单位四元数、固定不透明度；调用 **`gsplat.rasterization`**，得到 **`gs_render_rgb`**。  
- 失败或未满足条件：**占位随机高斯**，**`gs_render_rgb = None`**，**`gs_rasterized = false`**。

### NeRF / 第二个 Transformer

- **NeRF**：隐式中间表示；当前已替换为**简化体渲染 NeRF**（按像素生成针孔相机 rays，并在 `depth_prior` 附近采样做体积积分），便于在 3G 内存下跑通。  
- **第二个 Transformer**：建议表述为 **跨视角** 对 NeRF 渲染序列做 attention，与单图编码区分。

---

## 三、NYU Depth V2 使用注意

- 室内 RGB–D，深度有噪声；与对比方法保持相同裁剪与分辨率。  
- 划分：推荐 **Eigen** 索引文件；否则 80%/20% 固定种子划分。  
- 单帧场景下 NeRF 需在论文中明确：**深度监督 / 少视角 NeRF / 子集多视** 等设定。

**SD 与几何**：建议 ControlNet + 深度/法线条件，并加深度或与 NeRF 重渲染一致性损失。

本仓库已把 `StableDiffusionEnhancer` 替换为基于 **diffusers ControlNet(depth)** 的可执行实现；当 `pipeline.stable_diffusion_enhance: true` 时，会对 `enhanced_rgb` 做 img2img 增强，条件图来自预测深度 `pred_depth`。

---

## 四、配置与工程结构（与 README 对齐）

### `configs/default.yaml` 主要块

- **`data`**：`nyu_root`、`mat_path`、`split`、`image_size`、`rgb_normalize`  
- **`train`**：`batch_size`、`num_workers`、`device`  
- **`camera`**：`fov_deg`（用于生成 NeRF 的针孔相机 rays）  
- **`global_tx_downsample`**：global transformer 在进入 attention 前对 token 做空间下采样（降低注意力复杂度），以便提高 `data.image_size` 而不 OOM
- **`pipeline`**：`depth_transformer`、`nerf_middle`、`global_transformer`、`stable_diffusion_enhance`、`gaussian_splat`（布尔开关，供后续逻辑扩展；当前 `GaussianSplatBridge` 由 `gsplat` 段控制是否光栅化）  
- **`paths`**：`checkpoint_dir`、`output_dir`  
- **`gsplat`**：`rasterize`、`num_points`、`fov_deg`、`min_depth`、`base_scale`
- **`stable_diffusion`**：Stable Diffusion base model、depth ControlNet model 以及生成超参数（步数/strength/guidance 等）

### `PipelineConfig`（`scene_pipeline.py`）

- 必填：`image_size`、`pipeline_flags`、`device`  
- 默认：`rgb_normalize`、`gsplat`（字典，来自 YAML 根键 `gsplat`）  
- **`from_yaml(path)`**：读取 `default.yaml` 并构造 `SceneReconstructionPipeline`。

### 关键源码路径

| 模块 | 路径 |
|------|------|
| 流水线 | `src/pipeline/scene_pipeline.py` |
| 输入归一化 | `src/data/input_preprocess.py` |
| NYU 数据 | `src/data/nyu_depth_v2.py` |
| 深度 / NeRF / 融合 / SD / 3DGS | `src/models/*.py` |

---

## 五、环境与命令

```text
cd 3D_product
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-optional.txt
pip install -r requirements-3dgs.txt
```

```text
python scripts/run_smoke.py
python scripts/train_depth.py --config configs/default.yaml --epochs 1
python scripts/train_global_transformer.py --config configs/default.yaml --epochs 5
python scripts/export_scene_from_image.py --image path/to/photo.jpg --out_dir outputs/my_scene
```

**三维场景呈现**：3DGS 光栅化结果是 **`_gs_render.png`（二维图）**；真正的 **可旋转浏览** 依赖 **`_pointcloud.ply`**（或后续再接完整 3DGS `.ply`）。也可在代码里 `forward(..., export_dir=...)` 自动落盘（见 `README.md`）。

**ViT 与 `image_size`**：默认 ViT patch=16，**高、宽须能被 16 整除**；228 会触发断言。工程默认 **`[224, 304]`**（详见 `README.md`）。

---

## 六、流水线输出字段（论文/实验记录用）

与 `README.md` 中表格一致，补充语义：

- **`gaussian_means` / `gaussian_colors`**：光栅化成功时为 **反投影点 + 采样颜色**；否则为 **占位随机**，仅保证张量形状便于后续 loss 或调试。  
- **`gs_render_rgb`**：仅在 **gsplat 光栅化成功** 时为 `(B,3,H,W)`。  
- **`gs_rasterized`**：是否走通 CUDA 光栅化路径。

---

## 七、后续接入（实现落点）

- **NeRF**：`nerf_module.py` → 真实体渲染 + 深度监督（DS-NeRF 等）。  
- **3DGS**：`gaussian_splat.py` 已接 **gsplat**；完整原版训练可再对接 [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)。  
- **SD**：`enhancement.py` → ControlNet 等。

---

## 八、论文可写创新点（示例）

1. Transformer 深度在 NYU 上的精度与泛化。  
2. 几何条件下的扩散增强 + 深度/感知指标。  
3. 深度或 NeRF 与 3DGS / gsplat 渲染的衔接与对比。  
4. 输入尺寸与归一化策略对 ViT 深度与下游的影响。

---

日常命令与依赖表见 **`README.md`**。

## 使用训练权重导出（可选）

导出时可加载训练保存的权重（让 `pred_depth`、`nerf_rgb`、`fused_rgb` 不是随机初始化）：

- 深度网络：`--depth_ckpt checkpoints/depth_latest.pt`
- 深度+NeRF+global_tx：`--global_ckpt checkpoints/global_latest.pt`

导出脚本会优先自动加载 `checkpoints/depth_best.pt` 与 `checkpoints/global_best.pt`（如存在），用于把“训练记录（最优 epoch）”作为后续三维构建的语义先验。

训练历史文件：
- `checkpoints/depth_train_history.jsonl`
- `checkpoints/global_train_history.jsonl`
- 对应的 summary：`*_train_summary.json`
