<#
.SYNOPSIS
    Launch Aya Layer Surgery on Google Colab via Colab CLI (`colab.exe`) from Windows PowerShell.
.EXAMPLE
    .\scripts\run_colab_cli.ps1 -Config "configs/t4_16gb_8b_safety_tuned.yaml" -Task "safety" -Stage "all"
#>
param(
    [string]$Config = "configs/t4_16gb_8b_safety_tuned.yaml",
    [string]$Task = "safety",
    [string]$Stage = "all",
    [string]$Gpu = "T4",
    [string]$Session = "aya_surgery",
    [string]$ZipPath = "..\aya_layer_surgery_colab.zip"
)

$ErrorActionPreference = "Stop"

Write-Host "=== Aya Layer Surgery — Colab CLI Launcher ===" -ForegroundColor Cyan
Write-Host "Session    : $Session (GPU: $Gpu)"
Write-Host "Config     : $Config"
Write-Host "Task       : $Task"
Write-Host "Stage      : $Stage"

$colabExe = Get-Command colab -ErrorAction SilentlyContinue
if (-not $colabExe) {
    Write-Host "`n'colab' CLI not found on PATH. Install google/colab-cli or run inside Colab directly:" -ForegroundColor Yellow
    Write-Host "  python scripts/run_pipeline.py --config $Config --task $Task --stage $Stage --resume"
    exit 1
}

Write-Host "[1/3] Creating Colab GPU session '$Session' ($Gpu)..." -ForegroundColor Green
colab new --gpu $Gpu --session $Session

Write-Host "[2/3] Uploading archive '$ZipPath'..." -ForegroundColor Green
colab upload -s $Session $ZipPath /content/aya_layer_surgery_colab.zip

$hfTokenPath = Join-Path $env:USERPROFILE ".cache\huggingface\token"
$tmpScript = Join-Path $env:TEMP "aya_colab_bootstrap.py"
@"
import os, subprocess, sys
os.makedirs('/root/.cache/huggingface', exist_ok=True)
subprocess.run(['unzip', '-o', '/content/aya_layer_surgery_colab.zip', '-d', '/content/aya_layer_surgery'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', '/content/aya_layer_surgery/requirements.txt'], check=True)
print('SETUP_DONE')
"@ | Set-Content -Path $tmpScript -Encoding UTF8

colab exec -s $Session --timeout 300 -f $tmpScript
if (Test-Path $hfTokenPath) {
    colab upload -s $Session $hfTokenPath /root/.cache/huggingface/token
}

Write-Host "[3/3] Launching detached pipeline on '$Session'..." -ForegroundColor Green
$tmpLaunch = Join-Path $env:TEMP "aya_colab_launch.py"
@"
import subprocess, sys
with open('/content/aya_layer_surgery/pipeline.log', 'w') as lf:
    p = subprocess.Popen(
        [sys.executable, '-u', 'scripts/run_pipeline.py', '--config', '$Config', '--task', '$Task', '--stage', '$Stage', '--resume'],
        cwd='/content/aya_layer_surgery', stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
    )
print(f'STARTED_PID={p.pid} LOG=/content/aya_layer_surgery/pipeline.log')
"@ | Set-Content -Path $tmpLaunch -Encoding UTF8

colab exec -s $Session -f $tmpLaunch
Write-Host "Monitor logs via: colab download -s $Session /content/aya_layer_surgery/pipeline.log `$env:TEMP\pipeline.log; Get-Content -Tail 30 `$env:TEMP\pipeline.log" -ForegroundColor Cyan
Write-Host "Remember to run 'colab stop -s $Session' once completed." -ForegroundColor Yellow
