param(
    [Parameter(Mandatory = $true)]
    [string]$ReferenceAudioPath,

    [string]$OutputPresetPath = ".\voices\iosu_mtl_conds.pt",

    [double]$Exaggeration = 0.5
)

$ErrorActionPreference = "Stop"

. .\.venv\Scripts\Activate.ps1

if (-not (Test-Path $ReferenceAudioPath)) {
    throw "Reference audio not found: $ReferenceAudioPath"
}

uv pip install ml-dtypes==0.5.4 | Out-Null
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0 torchaudio==2.6.0 | Out-Null

$cudaCheck = python -c "import torch; import sys; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
    throw "CUDA is not available in the active .venv after reinstalling torch."
}

python .\create_voice_preset.py $ReferenceAudioPath --model multilingual --device cuda --exaggeration $Exaggeration --output $OutputPresetPath
if ($LASTEXITCODE -ne 0) {
    throw "Failed to rebuild voice preset."
}

Write-Host "Spanish voice preset rebuilt at $OutputPresetPath"