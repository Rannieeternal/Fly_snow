param(
    [string]$EnvName = "anti_fraud_asr",
    [string]$PythonVersion = "3.10",
    [string]$TorchVersion = "2.5.0",
    [string]$TorchVisionVersion = "0.20.0",
    [string]$TorchAudioVersion = "2.5.0",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu121"
)

$ErrorActionPreference = "Stop"

Write-Host "Creating conda environment '$EnvName' with Python $PythonVersion..."
conda create -n $EnvName python=$PythonVersion -y

Write-Host "Upgrading pip tooling..."
conda run -n $EnvName python -m pip install --upgrade pip setuptools wheel

Write-Host "Installing PyTorch GPU wheels from $TorchIndexUrl ..."
conda run -n $EnvName python -m pip install `
    torch==$TorchVersion `
    torchvision==$TorchVisionVersion `
    torchaudio==$TorchAudioVersion `
    --index-url $TorchIndexUrl

Write-Host "Installing FunASR runtime dependencies..."
conda run -n $EnvName python -m pip install `
    funasr `
    modelscope `
    huggingface_hub `
    soundfile `
    librosa

Write-Host "Verifying CUDA and FunASR availability..."
conda run -n $EnvName python scripts/verify_asr_gpu_env.py

Write-Host "ASR GPU environment '$EnvName' is ready."
