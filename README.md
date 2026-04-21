# NeRF-T-3DGs

毕设工程骨架：**RGB → 输入统一尺寸与归一化 → Transformer 深度 → NeRF（中间层）→ 跨视角 Transformer → Stable Diffusion（可选）→ 3D Gaussian Splatting（gsplat 可选光栅化）**，数据侧对接 **NYU Depth V2**。

## 依赖文件

| 文件 | 用途 |
|------|------|
| `requirements.txt` | PyTorch、timm、NYU/训练基础依赖 |
| `requirements-optional.txt` | Stable Diffusion / diffusers（可选） |
| `requirements-3dgs.txt` | gsplat 及 ninja、jaxtyping、rich（可选，需 CUDA） |

## 目录结构

- `configs/default.yaml`：`data`、`train`（含深度/感知/分组 lr 等，见下文 **`train` 小节**）、`camera`、`global_tx_downsample`、**`nerf`**、**`global_tx`**、`pipeline`、`paths`、**`gsplat`**、**`multiview`**
- `configs/multiview_manifest.example.json`：多视图 RGB-D + `c2w` 示例
- `src/data/nyu_depth_v2.py`：NYU `.mat` 或 `sync` 目录加载
- `src/data/multiview_scene_dataset.py`：**多视图**数据集（真实 **K**、**c2w**）
- `src/utils/camera_geometry.py`：针孔 **K + c2w → 世界系射线**（供 NeRF 使用）
- `src/data/input_preprocess.py`：`InputStage`（统一尺寸 + RGB 归一化）、`build_input_stage_from_data_cfg`
- `src/models/`：深度网络、**`nerf_module.py`（视图相关颜色 + 分层采样体渲染）**、**`global_fusion.py`（双段局部 stem + Transformer + 残差）**、**`perceptual_loss.py`（VGG 感知损失，训练可选）**、SD、**`gaussian_splat.py`**
- `.cursor/rules/readme-sync-architecture.mdc`：约定 **代码/架构变更须同步更新 README**（供 Cursor Agent 遵循）
- `src/models/enhancement.py`：Stable Diffusion + ControlNet(depth) 增强（可选）
- `src/pipeline/scene_pipeline.py`：`SceneReconstructionPipeline`、`PipelineConfig`、`load_yaml_config`、`from_yaml`
- `scripts/run_smoke.py`：前向烟测（无需数据集）
- `scripts/train_depth.py`：NYU 深度训练（与流水线共用 `InputStage` 配置）
- `scripts/train_global_transformer.py`：端到端训练（深度 + NeRF + global_tx；可选多视图与 NeRF 深度监督）
- `readme1.md`：技术路线、数据流图、论文表述要点（扩展版）

## 输入预处理（`InputStage`）

| 项 | 行为 |
|----|------|
| RGB | 双线性缩放到 `data.image_size`（高 × 宽）；再按 `rgb_normalize` 处理 |
| `rgb_normalize` | `imagenet`：ImageNet mean/std（ViT 预训练）；`none` / `unit`：保持 `[0,1]` |
| `depth`、`depth_valid_mask`（若存在） | 最近邻缩放到与 RGB 相同的 `image_size` |

## 深度网络与分辨率（重要）

当前默认骨干为 **timm `vit_base_patch16_224`**，`patch_size = 16`，要求 **输入高、宽均可被 16 整除**。  
深度网络默认使用 **timm ViT，`patch_size = 16`**，输入 **高、宽都必须能被 16 整除**。  
例如 **228 ÷ 16 余 4**，会在 `patch_embed` 处触发 **`AssertionError: Input height (228) should be divisible by patch size (16)`**。  
本仓库默认已改为 **`[224, 304]`**（304 也可被 16 整除）。若你改回 Eigen 常用 **228**，需同时换用 **非 16 patch** 的骨干，或对图像 **pad/crop 到 16 的倍数**。

## 环境

**虚拟环境只保留一个即可**：项目根目录统一使用 **`.venv`**（不要在仓库里再建 `.venv310`、`venv` 等多套，以免 Cursor/终端选错解释器）。

推荐 **Python 3.10**（与 gsplat 预编译 wheel、PyTorch cu124 等常见组合一致）。若本机有多个 Python，可用：

```text
cd 3D_product
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

可选：

```text
pip install -r requirements-optional.txt
pip install -r requirements-3dgs.txt
```

**Windows 一键配 PyTorch cu124 + gsplat 预编译**（写入同一 `.venv`，已存在则只补 pip 包；要清空重建加 `-Recreate`）：

```text
powershell -ExecutionPolicy Bypass -File scripts\setup_gsplat_env_win.ps1
```

若仍残留 **`.venv310`**（文件被占用时删不掉）：先**关掉**所有使用该环境的终端与 Cursor 里选中的旧解释器，再在项目根执行 **`powershell -ExecutionPolicy Bypass -File .\scripts\cleanup_old_venv310.ps1`**，或注销/重启后手动删文件夹。Cursor / VS Code 解释器请固定为 **`...\.venv\Scripts\python.exe`**（否则 `torch` / `PIL` 等会显示黄色未解析）。仓库含 **`.vscode/settings.json`**、根目录 **`pyrightconfig.json`**（`venv` 指向 `.venv`）。若仍发黄：**用「打开文件夹」打开本仓库根目录 `3D_product`**（不要只打开上级 `graduate`），再 `Ctrl+Shift+P` → **Python: Select Interpreter** → 选 `.venv\Scripts\python.exe`，最后 **Developer: Reload Window**。

**gsplat**：需 **NVIDIA GPU + CUDA**。安装后，在 CUDA 上且 `gsplat.rasterize: true` 时，`GaussianSplatBridge` 用预测深度反投影 + 采样像素构造高斯，调用 **`gsplat.rasterization`**，在流水线输出中得到 **`gs_render_rgb`**。  
未安装 gsplat、当前设备非 CUDA、或 `gsplat.rasterize: false` 时，回退为占位高斯，**`gs_render_rgb` 为 `None`**。  
Windows 预编译 wheel 见 [gsplat 文档](https://docs.gsplat.studio)。

## `configs/default.yaml` 中的 `gsplat`

| 键 | 含义 |
|----|------|
| `rasterize` | 是否尝试调用 gsplat 光栅化 |
| `num_points` | 每帧参与渲染的采样高斯数量（上限受 H×W 约束） |
| `fov_deg` | 反投影用针孔相机水平视场角（度） |
| `min_depth` | 深度 clamp 下限，避免除零 |
| `base_scale` | 各向同性高斯尺度初值 |

## `configs/default.yaml` 中的 `camera`（用于 NeRF rays）

当前 `SceneReconstructionPipeline` 会为每个像素生成针孔相机射线（`rays_o`/`rays_d`），不再是所有射线都指向 `(0,0,1)` 的占位。默认假设相机位姿为单位（相机在原点、朝向 +Z）。

| 键 | 含义 |
|----|------|
| `fov_deg` | 水平视场角（度）；用于从 `image_size` 推导 pinhole 内参并生成 `rays_d` |

## NeRF（`configs/default.yaml` → `nerf`）

实现见 **`src/models/nerf_module.py`**（`NeRFSceneRepresentation`），由 `PipelineConfig.nerf` 传入。

| 键 | 含义 |
|----|------|
| `hidden_dim` | MLP 隐层宽度（默认 192） |
| `num_hidden_layers` | MLP 隐层个数（默认 4） |
| `num_samples` | 每条射线采样点数（默认 40） |
| `near` / `far` | 无深度先验时的射线深度范围 |
| `prior_half_range` | 有 `depth_prior` 时在 `center±half_range` 内分层采样（略放宽可减轻斜射线与 z 深度不一致） |
| `pe_pos_freqs` / `pe_dir_freqs` | 位置 / 方向傅里叶特征层数（方向层数略高有利于视角相关外观） |
| `hierarchical_sampling` | `true` 且 `num_samples ≥ 8` 时：**粗采样 + 按权重重要性细采样**，再合并积分（NeRF 风格，同一 MLP 前向两次） |
| `view_dependent_rgb` | `true`（推荐）：**σ 仅由位置**决定，**RGB 由位置隐向量 + 方向编码**决定；`false` 时退化为位置与方向拼接后送入同一 MLP |

**省显存**：可降低 `num_samples` 或设 `hierarchical_sampling: false`。

## Global Transformer（`configs/default.yaml` → `global_tx`）

实现见 **`src/models/global_fusion.py`**（`CrossViewTransformerFusion`）。在流水线中接收 NeRF 输出的 RGB token；若 **`V=1`** 且 token 对应二维网格，会传入 **`spatial_hw`**，先做局部 stem（默认 **两段**「3×3 深度可分 + 1×1」）再进 **`TransformerEncoder`**（**`norm_first=True`**）。输出为 **残差修正**：`rgb + scale·tanh(Linear(·))` 后 **clamp 到 [0,1]**。**`V>1`** 时为每个视角加 **`nn.Embedding`**。

| 键 | 含义 |
|----|------|
| `dim` | Transformer `d_model` |
| `num_heads` / `num_layers` | 头数与编码器层数（默认层数已提高以利于画质，可按显存回调） |
| `dropout` | `TransformerEncoderLayer` dropout |
| `max_views` | 视角 embedding 表大小（需 ≥ 实际视角数） |
| `use_local_conv` | 是否在 `V=1` 且提供 `spatial_hw` 时启用局部卷积 stem |
| `use_deep_local_stem` | `true` 时使用 **两段** depthwise-separable 块；`false` 时仅一段 |
| `residual_scale_init` | 残差项初值系数（可学习标量初值） |

## `train`：深度监督、感知损失与分组学习率（`train_global_transformer.py`）

在 **`configs/default.yaml` → `train`** 中（也可用命令行覆盖）：

| 键 / 参数 | 含义 |
|-----------|------|
| `nerf_depth_weight` / `--nerf_depth_weight` | 参考视角 **NeRF 渲染深度** `nerf_depth` 与 **GT 深度**（mask 内 L1）；`0` 关闭 |
| `mv_nerf_depth_weight` / `--mv_nerf_depth_weight` | 多视图时 **第 1～V-1 视角** NeRF 深度与 `mv_depth` 的 L1（`mv_valid` 加权）；`0` 关闭 |
| `head_lr_mult` / `--head_lr_mult` | **NeRF + global_tx** 相对 **depth_net** 的学习率倍率（AdamW 分组） |
| `perceptual_weight` / `--perceptual_weight` | **`fused_rgb` 与 GT** 的 **VGG16 特征 L1**（`src/models/perceptual_loss.py`）；`0` 关闭；**首次启用会下载 VGG 权重** |
| `nerf_perceptual_weight` / `--nerf_perceptual_weight` | **`nerf_rgb` 与 GT** 的 VGG 特征 L1；`0` 关闭 |

命令行若省略上述参数，则使用 yaml 中数值；未在 yaml 写明时，深度相关默认约为 **`0.15` / `0.15` / `1.0`**，感知项默认见当前 `default.yaml`（亦可全置 `0` 以省显存与耗时）。

训练 checkpoint 策略（`scripts/train_global_transformer.py`）：
- 每个 epoch 结束都会更新 `checkpoints/global_latest.pt`（或你传入的 `--save_path`），用于断点续训。
- 每个 epoch 结束都会比较 `mean_loss`，仅当优于历史 best 时刷新 `checkpoints/global_best.pt`。

**注意：** 若 NeRF 或 `global_tx` 结构升级后，**旧 checkpoint 可能无法 strict 加载**，需重新训练或自行放宽 `load_state_dict` 策略。

## 多视图 NeRF（真实内参 K 与位姿 c2w）

在 **`scripts/train_global_transformer.py`** 中，可通过 **命令行** 或 **`configs/default.yaml` → `multiview`** 启用多视图数据：

| 配置 / 参数 | 含义 |
|-------------|------|
| `multiview.manifest` 或 `--multiview_manifest` | JSON manifest 路径（非空则使用 `MultiViewSceneDataset`，不再走 NYU 单帧） |
| `multiview.num_views` 或 `--multiview_num_views` | 每个样本抽取的视角数（≥2）；`0` 表示用 yaml 默认值 |
| `--mv_nerf_weight` | 多视图 NeRF **RGB** 光度损失权重（仅对 **第 1～V-1 视角**） |
| `train.mv_nerf_depth_weight` 等 | 多视图 **深度** 监督见上一节 **`mv_nerf_depth_weight`** |

Manifest 中每一帧需提供 **`rgb` / `depth`** 路径及 **`c2w`** 或 **`transform_matrix`**（4×4，**相机坐标系 → 世界坐标系**）。内参在场景级给出 **`width`、`height`、`fx`、`fy`、`cx`、`cy`**；数据集会按训练 `image_size` 自动缩放 **K**。坐标约定与流水线一致：**+X 右、+Y 下、+Z 前**（与单视图时用 `fov_deg` 生成的射线一致）。若数据来自 **COLMAP**，常见为 **w2c**，需先求逆再写入 **`c2w`**。

启用多视图后，流水线会额外输出 **`nerf_multiview_rgb`**、**`nerf_multiview_depth`**（均为 `(B, V, …)`）。参考视角（第 0 路）的 NeRF 仍用 **预测深度 `pred_depth`** 作射线采样先验；其余视角在训练中使用 **该视角 GT 深度** 作采样先验，以利于几何一致。

**与深度网络的关系：** **`DepthTransformerBackbone` 不使用 K、c2w，也不走 `camera_geometry`**。深度头始终是 **单张参考 RGB → 深度**，监督仍为参考视角的 GT 深度；多视图与真实位姿只用于 **NeRF 射线构建与多视图 RGB 监督**。若要让深度也利用多视图，需要另行设计损失或网络结构（当前仓库未实现）。

示例 manifest：见 **`configs/multiview_manifest.example.json`**。

## `configs/default.yaml` 中的 `stable_diffusion`（完整接入用）

当 `pipeline.stable_diffusion_enhance: true` 时，流水线会调用 `diffusers`：
- 使用 `StableDiffusionControlNetImg2ImgPipeline`
- 条件图来自 `depth_condition`（预测深度，归一化后转为深度灰度图）
- 初始图来自 `enhanced_rgb`（NeRF + global_tx 后）

模型会从 HuggingFace Hub 下载；如网络受限，建议设置 HF 账号或使用本地缓存。

使用方式：在 `configs/default.yaml` 中把 `pipeline.stable_diffusion_enhance: true`，然后运行
`python scripts/export_scene_from_image.py --image ...`。

## 数据

1. 将 `nyu_depth_v2_labeled.mat` 放到 `data/raw/nyu_depth_v2/`，或设置 `data.mat_path` 为绝对路径。
2. （推荐）将 Eigen 划分索引写入 `configs/eigen_train.txt`、`configs/eigen_test.txt`（每行一个 0-based 索引）；否则使用固定种子 80%/20%。

## 命令

```text
python scripts/run_smoke.py
python scripts/train_depth.py --config configs/default.yaml --epochs 1
python scripts/train_global_transformer.py --config configs/default.yaml --epochs 5
```

**单图全模块导出**（深度 → NeRF → global_tx → **SD** → **gsplat**，不写 `--no_sd`；需 CUDA、可选 `pip install -r requirements-optional.txt` 与 `requirements-3dgs.txt`）：

```text
python scripts/export_scene_from_image.py --image "D:\path\to\image.png" --out_dir outputs\my_scene
```

若 **`global_best.pt` / `global_latest.pt` 是旧版 NeRF 或 global_tx 结构** 训练的，脚本会 **跳过无法对齐的子模块** 并打印警告，其余模块仍导出；要完全匹配请用当前代码 **重新训练** 后导出，或加 **`--no_auto_ckpt`** 全程用随机初始化 NeRF/global（仅深度可来自单独 `depth_ckpt`）。

PowerShell 封装（默认图路径可在脚本内改）：`scripts/run_full_export_single_image.ps1`。

多视图端到端训练示例（需自备 manifest 与图像）：

```text
python scripts/train_global_transformer.py --config configs/default.yaml --epochs 5 ^
  --multiview_manifest path/to/manifest.json --multiview_num_views 4
```

### 单图导出「三维场景」相关文件（3DGS 之后）

在 **项目根目录** 执行：

```text
python scripts/export_scene_from_image.py --image path/to/photo.jpg --out_dir outputs/my_scene
```

如需使用训练得到的权重，建议加上 checkpoint：

```text
python scripts/export_scene_from_image.py --image path/to/photo.jpg --out_dir outputs/my_scene --global_ckpt checkpoints/global_latest.pt
```

当前也支持“自动选择最优权重”：如果你不传 `--depth_ckpt/--global_ckpt`，脚本会默认优先加载
`checkpoints/depth_best.pt` 和 `checkpoints/global_best.pt`（否则退回 `*_latest.pt`）。

会生成（前缀默认 `scene`）：

- **`scene_gs_render.png`**：gsplat 在当前相机下的 **渲染图**（无 CUDA/未装 gsplat 时可能不生成）。
- **`scene_pointcloud.ply`**：**彩色点云**（高斯中心），用 **MeshLab / CloudCompare / Blender** 打开即可 **旋转浏览三维场景**。
- **`scene_depth.png`**、**`scene_enhanced.png`**：深度与增强 RGB 参考。
- **`scene_manifest.txt`**：文件列表与说明。

编程调用时可在 `pipeline.forward(batch, export_dir="outputs/run1", export_prefix="room")` 中传入 **`export_dir`**，会在前向结束时自动落盘同样内容。

## 流水线输出（`SceneReconstructionPipeline.forward`）

| 键 | 说明 |
|----|------|
| `pred_depth` | 深度网络输出 `(B, H, W)` |
| `nerf_rgb` | NeRF RGB `(B, 3, H, W)` |
| `nerf_depth` | NeRF 体渲染期望深度 `(B, H, W)`（沿射线权重积分） |
| `nerf_multiview_rgb` | 多视图模式下各视角 NeRF RGB `(B, V, 3, H, W)`；未启用时为 **`None`** |
| `nerf_multiview_depth` | 多视图模式下各视角 NeRF 深度 `(B, V, H, W)`；未启用时为 **`None`** |
| `fused_rgb` | 跨视角 Transformer 后 `(B, 3, H, W)` |
| `enhanced_rgb` | SD 增强后（未启用 SD 时同 `fused_rgb`） |
| `gaussian_means` | 高斯中心 `(B, N, 3)`（光栅化成功时为反投影点；否则为占位随机） |
| `gaussian_colors` | 高斯颜色 `(B, N, 3)` |
| `gs_render_rgb` | gsplat 渲染图 `(B, 3, H, W)` 或 **`None`** |
| `gs_rasterized` | 标量张量 `0/1`，是否实际执行光栅化 |

## 后续接入

- **NeRF**：已具备分层采样、yaml 可配与 **渲染深度监督**；可再换哈希网格 / 更大网络等。
- **3DGS**：已接 **gsplat**；完整 COLMAP 训练流程可再对接 [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)。
- **Stable Diffusion**：`src/models/enhancement.py` 中实现 ControlNet 等。

## 文档

扩展说明见同目录 **`readme1.md`**。

### 文档与架构同步（维护约定）

对本仓库做 **代码或架构级变更**（新模块、配置键、训练目标、流水线输出、CLI、依赖等）时，应 **在同一批改动中更新本 `README.md`** 的对应小节（目录结构、配置表、命令、流水线输出表等），避免文档与实现脱节。

使用 **Cursor** 时，项目内 **`.cursor/rules/readme-sync-architecture.mdc`** 已写明该约定，供 Agent 默认遵循（若某次任务中你明确说「不要改 README」，则以你的指令为准）。
