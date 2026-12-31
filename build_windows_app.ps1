$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$uv = Join-Path $PSScriptRoot '.tools\uv\uv.exe'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $uv) -or -not (Test-Path -LiteralPath $python)) {
    throw 'Run setup.ps1 first so this project has its local Python environment.'
}

& $uv pip install --python $python --cache-dir (Join-Path $PSScriptRoot '.tools\uv-cache') 'pyinstaller>=6,<7'
if ($LASTEXITCODE -ne 0) { throw 'Could not install PyInstaller.' }

& $python -m PyInstaller --noconfirm --clean --onefile --windowed --name LocalShorts desktop_app.py
if ($LASTEXITCODE -ne 0) { throw 'Windows app build failed.' }

Write-Host "Windows app created: $(Join-Path $PSScriptRoot 'dist\LocalShorts.exe')"
Write-Host 'Keep the EXE in this project folder tree; it uses the local model and Python setup.'
