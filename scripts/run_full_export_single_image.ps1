# 单图跑通完整流水线：Depth → NeRF → Global Transformer → Stable Diffusion → 3DGS → 导出 PLY/渲染图
# 依赖：configs/default.yaml 中 pipeline 全开（默认已开）；需 CUDA + PyTorch、diffusers、gsplat（见 README）
#
# 用法（PowerShell，在项目根 3D_product 下执行）:
#   .\scripts\run_full_export_single_image.ps1
#   .\scripts\run_full_export_single_image.ps1 -Image "D:\path\to\photo.png" -OutDir "outputs\my_run"

param(
    [string]$Image = "D:\course\graduate\database\nyu depth v2\RGB\image_0000_color.png",
    [string]$OutDir = "outputs\nyu_image_0000_full",
    [string]$Config = "configs\default.yaml",
    [string]$Prefix = "scene"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path -LiteralPath $Image)) {
    Write-Error "找不到图片: $Image"
}

$py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "[run] ROOT=$Root" -ForegroundColor Cyan
Write-Host "[run] image=$Image" -ForegroundColor Cyan
Write-Host "[run] out=$OutDir (不写 --no_sd，SD 按 yaml 开启)" -ForegroundColor Cyan

& $py scripts/export_scene_from_image.py `
    --image $Image `
    --out_dir $OutDir `
    --config $Config `
    --prefix $Prefix
