# Builds dist\LiveLens (onedir) with all output and temp files on D: (C: is nearly full).
# Usage: powershell -ExecutionPolicy Bypass -File packaging\build.ps1 [-Smoke]
#   -Smoke also builds LiveLens-smoke.exe (console) that loads every encoder; delete it before shipping.
param([switch]$Smoke)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$out = "D:\Downloads\LiveLens_app_v2\build"
New-Item -ItemType Directory -Force "$out\tmp" | Out-Null
$env:TMP = "$out\tmp"; $env:TEMP = "$out\tmp"
# Stage the heatmap model (Organika/sdxl-detector, pinned rev in scoring.py) as real files; the HF cache uses symlinks.
$rev = "b37fede8562cb72b89ec201c0987f96ba21b518a"
$src = "$env:USERPROFILE\.cache\huggingface\hub\models--Organika--sdxl-detector"
$dst = "$out\hf_hub\models--Organika--sdxl-detector"
if (-not (Test-Path "$dst\snapshots\$rev\model.safetensors")) {
    New-Item -ItemType Directory -Force "$dst\snapshots\$rev", "$dst\.no_exist\$rev" | Out-Null
    foreach ($f in "config.json", "model.safetensors", "preprocessor_config.json") {
        [IO.File]::Copy((Get-Item "$src\snapshots\$rev\$f").FullName, "$dst\snapshots\$rev\$f", $true)
    }
    Copy-Item "$src\.no_exist\$rev\*" "$dst\.no_exist\$rev\"
}
if ($Smoke) { $env:LIVELENS_SMOKE = "$out\smoke.py" } else { Remove-Item Env:LIVELENS_SMOKE -ErrorAction SilentlyContinue }
& "$repo\.venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean `
    --workpath "$out\work" --distpath "$out\dist" "$repo\packaging\livelens.spec"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }
"Built $out\dist\LiveLens"
