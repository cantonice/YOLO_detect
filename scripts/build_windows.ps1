param(
    [string]$AppName = "YOLODetect",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

Write-Host "[1/4] Installing build dependencies..."
python -m pip install -r requirements-build.txt

if ($Clean) {
    Write-Host "[2/4] Cleaning old artifacts..."
    if (Test-Path build) { Remove-Item -Recurse -Force build }
    if (Test-Path dist) { Remove-Item -Recurse -Force dist }
}

Write-Host "[3/4] Building Windows executable with PyInstaller..."
python -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --name $AppName `
    --collect-all PySide6 `
    --collect-all shiboken6 `
    --hidden-import onnxruntime `
    --paths . `
    yolo_detect/app/main.py

Write-Host "[4/4] Build completed. Output: dist/$AppName/"
