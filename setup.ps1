# One-time setup for the EECE 490 face recognition project on a new Windows computer.
#
# Run it from this folder in PowerShell:
#     powershell -ExecutionPolicy Bypass -File .\setup.ps1
#
# Needs: Windows 10/11, internet, and any Python 3 install (python.org or the Microsoft Store).
# It creates a Python 3.11 environment in .venv inside this folder (about 1 GB without a
# GPU, about 3 GB with an NVIDIA GPU) and checks that everything works.
#
#   -Cpu        install the CPU-only PyTorch even if an NVIDIA GPU is present
#   -VenvPath   put the environment somewhere else (default: .venv in this folder)

param(
    [switch]$Cpu,
    [string]$VenvPath = (Join-Path $PSScriptRoot ".venv")
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if ($PSScriptRoot.Length -gt 110) {
    Write-Host "WARNING: this folder's path is very long ($($PSScriptRoot.Length) characters)." -ForegroundColor Yellow
    Write-Host "PyTorch can fail to load from long paths on Windows. If setup fails at the last step," -ForegroundColor Yellow
    Write-Host "move the folder somewhere short, e.g. C:\Users\<you>\Downloads, and run it again." -ForegroundColor Yellow
}

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $found = Get-ChildItem -Path "$env:APPDATA\Python", "$env:LOCALAPPDATA\Python", "$env:LOCALAPPDATA\Programs\Python" -Recurse -Filter uv.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { return $found.FullName }
    return $null
}

function Find-Python {
    foreach ($c in @("py", "python", "python3")) {
        $g = Get-Command $c -ErrorAction SilentlyContinue
        if (-not $g) { continue }
        # The Microsoft Store placeholder "python" only opens the Store; a real Python prints its version.
        $v = & $g.Source --version 2>$null
        if ($LASTEXITCODE -eq 0 -and "$v" -like "Python 3*") { return $g.Source }
    }
    return $null
}

Write-Host "== 1/5 Getting the uv Python manager" -ForegroundColor Cyan
$uv = Find-Uv
if (-not $uv) {
    $py = Find-Python
    if (-not $py) {
        throw "No Python found. Install Python 3 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run this script again."
    }
    & $py -m pip install --user --upgrade uv
    if ($LASTEXITCODE -ne 0) { throw "pip could not install uv." }
    # Ask that Python where pip put uv.exe (its per-user Scripts folder).
    $scripts = & $py -c "import os, sysconfig; print(sysconfig.get_path('scripts', os.name + '_user'))"
    $candidate = Join-Path "$scripts".Trim() "uv.exe"
    if (Test-Path $candidate) { $uv = $candidate } else { $uv = Find-Uv }
    if (-not $uv) { throw "uv was installed but uv.exe could not be found. Close and reopen PowerShell, then run this script again." }
}
Write-Host "uv: $uv"

Write-Host "== 2/5 Creating the Python 3.11 environment at $VenvPath" -ForegroundColor Cyan
if (-not (Test-Path (Join-Path $VenvPath "Scripts\python.exe"))) {
    & $uv venv --python 3.11 $VenvPath
    if ($LASTEXITCODE -ne 0) { throw "Could not create the environment." }
}
$env:VIRTUAL_ENV = $VenvPath
$python = Join-Path $VenvPath "Scripts\python.exe"

Write-Host "== 3/5 Installing PyTorch" -ForegroundColor Cyan
$hasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($hasNvidia -and -not $Cpu) {
    Write-Host "NVIDIA GPU found - installing the CUDA build (big download)."
    $torchIndex = "https://download.pytorch.org/whl/cu126"
} else {
    Write-Host "No NVIDIA GPU (or -Cpu) - installing the CPU build. FaceNet/MTCNN will be slower."
    $torchIndex = "https://download.pytorch.org/whl/cpu"
}
& $uv pip install torch torchvision --index-url $torchIndex
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed." }

Write-Host "== 4/5 Installing OpenCV, dlib, face_recognition, FaceNet and tools" -ForegroundColor Cyan
# opencv < 5: OpenCV 5 removed the Haar cascade detector.
# dlib-bin: prebuilt dlib wheel, so no C++ compiler / CMake is needed.
# setuptools < 81: face_recognition_models still uses pkg_resources.
& $uv pip install "opencv-python<5" dlib-bin face_recognition_models Click pandas matplotlib scikit-learn tqdm requests Pillow "setuptools<81" cv2-enumerate-cameras customtkinter
if ($LASTEXITCODE -ne 0) { throw "Package install failed." }
# --no-deps: these two pin old dlib / torch versions that would not install on Python 3.11.
& $uv pip install --no-deps face_recognition facenet-pytorch
if ($LASTEXITCODE -ne 0) { throw "face_recognition / facenet-pytorch install failed." }

Write-Host "== 5/5 Checking everything (first run downloads the FaceNet weights, ~107 MB)" -ForegroundColor Cyan
& $python -W ignore -c @"
import torch, numpy as np, facekit as fk
print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')
s = fk.FaceSystem(verbose=False)
s.analyze(np.full((480, 640, 3), 128, np.uint8))
print('All 7 face models loaded OK.')
print('Cameras:', fk.list_cameras() or 'none found')
"@
if ($LASTEXITCODE -ne 0) { throw "The check failed - see the error above." }

Write-Host ""
Write-Host "Setup complete. From now on, double-click 'Start Face Lab.bat' to open the app." -ForegroundColor Green
