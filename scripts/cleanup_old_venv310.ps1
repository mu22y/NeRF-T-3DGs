# 在已改用 .venv 后，删除残留的 .venv310（需无进程占用该目录下的 python.exe）
# 请先：关闭所有使用该 venv 的终端 / Cursor 集成终端，再在项目根执行：
#   powershell -ExecutionPolicy Bypass -File .\scripts\cleanup_old_venv310.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$old = Join-Path $Root ".venv310"
if (-not (Test-Path $old)) {
    Write-Host "No .venv310 found. Nothing to do." -ForegroundColor Green
    exit 0
}
Write-Host "Removing: $old" -ForegroundColor Yellow
# cmd rd 有时比 Remove-Item 更少遇到「拒绝访问」
cmd /c "rd /s /q `"$old`""
if (Test-Path $old) {
    Write-Error "删除失败：仍有程序占用 .venv310（例如 Python）。请关掉相关终端/IDE 后重试，或注销/重启后再运行本脚本。"
}
Write-Host "Done." -ForegroundColor Green
