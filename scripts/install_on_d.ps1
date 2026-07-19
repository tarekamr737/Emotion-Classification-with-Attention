<#!
.SYNOPSIS
Install project dependencies while keeping pip and temporary files on D:.
#>

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$cacheRoot = Join-Path $projectRoot ".cache"
$temporaryRoot = Join-Path $cacheRoot "tmp"
$pipCache = Join-Path $cacheRoot "pip"
$hfCache = Join-Path $cacheRoot "huggingface"
New-Item -ItemType Directory -Force -Path $temporaryRoot, $pipCache, $hfCache | Out-Null

$env:EMOTION_PROJECT_ROOT = $projectRoot
$env:TEMP = $temporaryRoot
$env:TMP = $temporaryRoot
$env:PIP_CACHE_DIR = $pipCache
$env:HF_HOME = $hfCache
$env:HF_DATASETS_CACHE = Join-Path $hfCache "datasets"
$env:TRANSFORMERS_CACHE = Join-Path $hfCache "hub"

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
& $python -m pip install --requirement (Join-Path $projectRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

exit 0
