#Requires -Version 5.1
<#
.SYNOPSIS
  Windows: 在项目根目录创建/复用 .venv（Python 3.10）+ PyTorch 2.4 (cu124) + gsplat 预编译轮子（避免 JIT 编译失败）。

.DESCRIPTION
  需已安装 Python 3.10（建议 `py -3.10` 可用）与 NVIDIA 驱动。CUDA 12.8 驱动可运行 cu124 的 PyTorch wheel。

.PARAMETER VenvDir
  相对工程根目录的虚拟环境目录名，默认 .venv（全项目只保留这一份即可）

.PARAMETER Recreate
  若该目录已存在，先删除再重建（会清空已装包）

.PARAMETER LocalGsplatWheel
  若无法访问 github.com，可先从浏览器下载官方 .whl 到本机，再传入该文件路径（跳过在线 index）。

.EXAMPLE
  cd D:\course\graduate\3D_product
  .\scripts\setup_gsplat_env_win.ps1

  .\scripts\setup_gsplat_env_win.ps1 -LocalGsplatWheel D:\downloads\gsplat-1.5.3+pt24cu124-cp310-cp310-win_amd64.whl

  # 若在「VS Developer Command Prompt」等 cmd.exe 窗口中，.ps1 不会按 PowerShell 执行，请改用:
  #   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_gsplat_env_win.ps1
#>
param(
    [string]$VenvDir = ".venv",
    [string]$LocalGsplatWheel = "",
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$py = Get-Command py -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "未找到 Windows Python Launcher (py)。请安装 Python 3.10 并勾选 ""py launcher""，或使用完整路径创建 venv。"
}

$venvPath = Join-Path $Root $VenvDir
Write-Host "setup: project root = $Root" -ForegroundColor Cyan

if (Test-Path $venvPath) {
    if ($Recreate) {
        Write-Host "setup: removing existing $VenvDir (-Recreate)" -ForegroundColor Yellow
        Remove-Item -Recurse -Force $venvPath
    } else {
        Write-Host "setup: venv already exists -> $VenvDir (skip create; will pip install / upgrade)" -ForegroundColor Yellow
    }
}

if (-not (Test-Path $venvPath)) {
    Write-Host "setup: creating venv with Python 3.10 -> $VenvDir" -ForegroundColor Cyan
    & py -3.10 -m venv $venvPath
}

$venvScripts = Join-Path $venvPath "Scripts"
$python = Join-Path $venvScripts "python.exe"
$pip = Join-Path $venvScripts "pip.exe"
if (-not (Test-Path $python)) {
    Write-Error "venv 创建失败: $python 不存在"
}

& $python -m pip install -U pip

# Match gsplat pt24cu124 wheel; cu124 PyTorch runs on CUDA 12.x drivers.
Write-Host "setup: pip install torch==2.4.1 torchvision==0.19.1 (cu124) ..." -ForegroundColor Cyan
& $pip install torch==2.4.1 torchvision==0.19.1 --index-url "https://download.pytorch.org/whl/cu124"

Write-Host "setup: pip install -r requirements.txt ..." -ForegroundColor Cyan
& $pip install -r (Join-Path $Root "requirements.txt")

$optReq = Join-Path $Root "requirements-optional.txt"
if (Test-Path $optReq) {
    Write-Host "setup: pip install -r requirements-optional.txt (diffusers, etc.) ..." -ForegroundColor Cyan
    & $pip install -r $optReq
}

# pip sometimes leaves transformers 5.x if the venv was partially upgraded; diffusers<0.31 needs FLAX_WEIGHTS_NAME from transformers 4.x
Write-Host "setup: enforce transformers<5 (required for diffusers<0.31 + torch 2.4) ..." -ForegroundColor Cyan
& $pip install "transformers>=4.36.0,<5.0.0" --force-reinstall

Write-Host "setup: pip install gsplat deps + wheel ..." -ForegroundColor Cyan
& $pip install ninja jaxtyping rich
if ($LocalGsplatWheel -ne "" -and (Test-Path -LiteralPath $LocalGsplatWheel)) {
    Write-Host "setup: installing gsplat from local wheel: $LocalGsplatWheel" -ForegroundColor Cyan
    & $pip install $LocalGsplatWheel
} else {
    Write-Host "setup: gsplat from index (requires reaching github.com for the wheel file) ..." -ForegroundColor Cyan
    & $pip install gsplat --index-url "https://docs.gsplat.studio/whl/pt24cu124"
}

Write-Host ""
Write-Host "Done. Activate then run export, e.g.:" -ForegroundColor Green
Write-Host "  .\$VenvDir\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host "  python scripts\export_scene_from_image.py --image <your.png>" -ForegroundColor Yellow
