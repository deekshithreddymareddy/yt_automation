# One-time ONLINE setup. All downloaded tools and Python packages stay in this project.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$toolsDir = Join-Path $PSScriptRoot '.tools'
New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
$env:UV_CACHE_DIR = Join-Path $toolsDir 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $toolsDir 'python'
$env:UV_PYTHON_BIN_DIR = Join-Path $toolsDir 'python-bin'
$env:UV_NO_MODIFY_PATH = '1'

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $Arguments" }
}

$uv = Join-Path $toolsDir 'uv\uv.exe'
if (-not (Test-Path -LiteralPath $uv)) {
    $uvZip = Join-Path $toolsDir 'uv.zip'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile $uvZip
    Expand-Archive -LiteralPath $uvZip -DestinationPath (Join-Path $toolsDir 'uv') -Force
}
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Invoke-Checked $uv @('venv', '--python', '3.11', '--managed-python', '.venv')
}
Invoke-Checked $python @('-c', 'import sys; assert sys.version_info[:2] == (3, 11), sys.version')
Invoke-Checked $uv @('pip', 'install', '--python', $python, 'torch==2.9.1', '--index-url', 'https://download.pytorch.org/whl/cu128')
Invoke-Checked $uv @('pip', 'install', '--python', $python, '-r', 'requirements-setup.txt', '--upgrade-package', 'yt-dlp', '--upgrade-package', 'yt-dlp-ejs')
Invoke-Checked $uv @('pip', 'check', '--python', $python)
$resolved = & $uv pip freeze --python $python
if ($LASTEXITCODE -ne 0) { throw 'Could not record resolved dependencies.' }
$resolved | Set-Content -Encoding UTF8 -LiteralPath 'requirements-resolved.txt'
# Royalty-free music beds and sound effects for Autopilot and clips: synthesized here, nothing is downloaded.
Invoke-Checked $python @('sounds.py')

$ffmpegRoot = Join-Path $toolsDir 'ffmpeg'
$installedFfmpeg = @(Get-ChildItem -LiteralPath $ffmpegRoot -Filter ffmpeg.exe -Recurse -ErrorAction SilentlyContinue)
if ($installedFfmpeg.Count -eq 0) {
    $ffmpegZip = Join-Path $toolsDir 'ffmpeg.zip'
    $url = 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip'
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $ffmpegZip
    $hashText = (Invoke-WebRequest -UseBasicParsing -Uri "$url.sha256").Content
    $hashMatch = [regex]::Match([string]$hashText, '[a-fA-F0-9]{64}')
    if (-not $hashMatch.Success) { throw 'No SHA256 found for FFmpeg download.' }
    if ((Get-FileHash -LiteralPath $ffmpegZip -Algorithm SHA256).Hash -ne $hashMatch.Value) {
        throw 'FFmpeg checksum mismatch. Rerun setup to download again.'
    }
    Expand-Archive -LiteralPath $ffmpegZip -DestinationPath $ffmpegRoot -Force
}
# YouTube's JS challenges require a runtime as well as yt-dlp-ejs (included in
# yt-dlp[default]). Keep Deno local; no system installation or PATH edits.
$deno = Join-Path $toolsDir 'deno\deno.exe'
if (-not (Test-Path -LiteralPath $deno)) {
    $denoZip = Join-Path $toolsDir 'deno.zip'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/denoland/deno/releases/latest/download/deno-x86_64-pc-windows-msvc.zip' -OutFile $denoZip
    Expand-Archive -LiteralPath $denoZip -DestinationPath (Join-Path $toolsDir 'deno') -Force
}
Invoke-Checked $deno @('--version')
Write-Host 'Setup installed, including yt-dlp and local Deno for YouTube downloads.'
Write-Host 'Next: start_ollama.ps1 in a separate terminal, download_models.py, then gpu_test.py.'
Write-Host 'For the Autopilot narrator voice (about 350 MB): .\.venv\Scripts\python.exe download_models.py --voice'
Write-Host 'No model weights were downloaded by this script. See README.md for exact commands.'

