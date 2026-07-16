param(
    [string]$EnvName = "anti_fraud_gpu",
    [string]$PythonVersion = "3.11",
    [string]$TorchVersion = "2.5.0",
    [string]$TorchVisionVersion = "0.20.0",
    [string]$TorchAudioVersion = "2.5.0",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu121",
    [string]$PaddleVersion = "3.2.0",
    [string]$PaddleWheelIndex = "https://www.paddlepaddle.org.cn/packages/stable/cu118/",
    [string]$PaddleOCRVersion = "",
    [string]$FfmpegBinDir = ""
)

$ErrorActionPreference = "Stop"

function Install-PipPackage {
    param(
        [string]$TargetEnv,
        [string[]]$Packages
    )

    & conda run -n $TargetEnv python -m pip install @Packages
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed in environment '$TargetEnv' for packages: $($Packages -join ' ')"
    }
}

Write-Host "Creating conda environment '$EnvName' with Python $PythonVersion..."
conda create -n $EnvName python=$PythonVersion -y

Write-Host "Upgrading pip tooling..."
conda run -n $EnvName python -m pip install --upgrade pip setuptools wheel

Write-Host "Installing project runtime dependencies..."
Install-PipPackage -TargetEnv $EnvName -Packages @(
    "fastapi",
    "uvicorn",
    "pydantic",
    "langgraph",
    "pillow",
    "pytest"
)

Write-Host "Installing PyTorch GPU wheels from $TorchIndexUrl ..."
Install-PipPackage -TargetEnv $EnvName -Packages @(
    "torch==$TorchVersion",
    "torchvision==$TorchVisionVersion",
    "torchaudio==$TorchAudioVersion",
    "--index-url",
    $TorchIndexUrl
)

Write-Host "Installing FunASR runtime dependencies..."
Install-PipPackage -TargetEnv $EnvName -Packages @(
    "funasr",
    "modelscope",
    "huggingface_hub",
    "soundfile",
    "librosa"
)

Write-Host "Installing PaddlePaddle GPU from $PaddleWheelIndex ..."
Install-PipPackage -TargetEnv $EnvName -Packages @(
    "paddlepaddle-gpu==$PaddleVersion",
    "-i",
    $PaddleWheelIndex
)

if ([string]::IsNullOrWhiteSpace($PaddleOCRVersion)) {
    Write-Host "Installing latest PaddleOCR inference package..."
    Install-PipPackage -TargetEnv $EnvName -Packages @("paddleocr")
}
else {
    Write-Host "Installing PaddleOCR==$PaddleOCRVersion ..."
    Install-PipPackage -TargetEnv $EnvName -Packages @("paddleocr==$PaddleOCRVersion")
}

if (-not [string]::IsNullOrWhiteSpace($FfmpegBinDir)) {
    $resolvedFfmpegDir = Resolve-Path $FfmpegBinDir
    $envRoot = conda run -n $EnvName python -c "import sys; print(sys.prefix)" | Select-Object -Last 1
    $targetBin = Join-Path $envRoot.Trim() "Library\bin"
    New-Item -ItemType Directory -Force -Path $targetBin | Out-Null
    foreach ($exe in @("ffmpeg.exe", "ffprobe.exe", "ffplay.exe")) {
        $source = Join-Path $resolvedFfmpegDir $exe
        if (Test-Path $source) {
            Copy-Item -LiteralPath $source -Destination (Join-Path $targetBin $exe) -Force
        }
    }
    Write-Host "Copied available ffmpeg binaries from $resolvedFfmpegDir to $targetBin"
}

Write-Host "Verifying unified GPU environment..."
& conda run -n $EnvName python scripts/verify_unified_gpu_env.py
if ($LASTEXITCODE -ne 0) {
    throw "Unified GPU environment verification failed for '$EnvName'."
}

Write-Host "Unified GPU environment '$EnvName' is ready."
