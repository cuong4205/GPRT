param(
    [string]$Study = 'outputs/gprt_vs_gp_validation',
    [int]$Workers = 6,
    [int]$AwaitProcess = 0
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$ProjectPython = '.venv/Scripts/python.exe'
$Train = 'scripts/compare_drone_gp_gprt.py'
$Verify = 'scripts/verify_drone_gp_gprt.py'
$First = Join-Path $Study '01_selector_elites'
$Second = Join-Path $Study '02_training_variants'
$Archive = Join-Path $Study '02_archive_reuse'
$Confirm = Join-Path $Study '03_confirmation'

function Invoke-StudyStep([string]$Label, [string[]]$Arguments) {
    Write-Output "$(Get-Date -Format s) $Label"
    & $ProjectPython -u @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Label exited with code $LASTEXITCODE"
    }
}

function Import-CompletedPilot([string]$Prefill, [string]$Destination) {
    if (-not (Test-Path -LiteralPath $Prefill)) { return }
    $SourceRoot = (Resolve-Path -LiteralPath $Prefill).Path
    foreach ($Policy in Get-ChildItem -LiteralPath $SourceRoot -Recurse -Filter 'policy.json' -File) {
        $Relative = [IO.Path]::GetRelativePath($SourceRoot, $Policy.DirectoryName)
        $Arm = Join-Path $Destination $Relative
        if (Test-Path -LiteralPath $Arm) { continue }
        $Seed = Split-Path -Parent $Arm
        New-Item -ItemType Directory -Force -Path $Seed | Out-Null
        foreach ($Name in @('benchmark.json', 'initial_screening.json')) {
            $Incoming = Join-Path $Policy.Directory.Parent.FullName $Name
            $Existing = Join-Path $Seed $Name
            if (Test-Path -LiteralPath $Existing) {
                if ((Get-FileHash -LiteralPath $Incoming).Hash -ne (Get-FileHash -LiteralPath $Existing).Hash) {
                    throw "Prefilled benchmark or screening differs: $Incoming"
                }
            } else {
                Copy-Item -LiteralPath $Incoming -Destination $Existing
            }
        }
        Copy-Item -LiteralPath $Policy.DirectoryName -Destination $Arm -Recurse
    }
}

if ($AwaitProcess -gt 0) {
    while (Get-Process -Id $AwaitProcess -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 30
    }
}

Invoke-StudyStep 'Complete common selector and elite ablation' @($Train, '--output', $First,
    '--arms', 'gp', 'elite4', 'elite2', '--seeds', '83', '84', '--workers', $Workers)
$StressPrefill = Join-Path $Study '02_stress_prefill'
$VariantsPrefill = Join-Path $Study '02_variants_prefill'
Import-CompletedPilot $StressPrefill $Second
Import-CompletedPilot $VariantsPrefill $Second
Invoke-StudyStep 'Compare difficulty, reference reward, subtree generation and larger Transformer' @(
    $Train, '--output', $Second, '--arms', 'gp_stress', 'stress', 'reference', 'subtree', 'larger',
    '--seeds', '83', '84', '--workers', $Workers, '--memo-from', $First, '--memo-from', $StressPrefill,
    '--memo-from', $VariantsPrefill)
Invoke-StudyStep 'Compare train-only elite reuse with GP and GPRT' @($Train, '--output', $Archive,
    '--arms', 'gp_archive', 'elite2_archive', '--seeds', '83', '84', '--workers', $Workers,
    '--memo-from', $First, '--memo-from', $Second)
Invoke-StudyStep 'Lock one GP and one GPRT setup per fold using validation' @($Verify, 'plan',
    '--output', $Confirm, '--pilot', $First, '--pilot', $Second, '--pilot', $Archive)
Invoke-StudyStep 'Train the locked GP/GPRT study with six fresh seeds' @($Train, '--output', $Confirm,
    '--plan', (Join-Path $Confirm 'selection_plan.json'), '--workers', $Workers)
Invoke-StudyStep 'Audit and seal final checkpoint policies' @($Verify, 'freeze', '--output', $Confirm)
$ColdJob = Start-Job -WorkingDirectory (Get-Location).Path -ArgumentList $ProjectPython, $Verify, $Confirm -ScriptBlock {
    param($Python, $Verifier, $Directory)
    & $Python -u $Verifier reproduce --output $Directory
    if ($LASTEXITCODE -ne 0) { throw "Cold reproduction exited with code $LASTEXITCODE" }
}
Invoke-StudyStep 'Independently replay every selected tree on validation' @($Verify, 'validation', '--output',
    $Confirm, '--workers', $Workers)
Invoke-StudyStep 'Run held-out test on every 100-customer instance' @($Verify, 'test', '--output',
    $Confirm, '--workers', $Workers)
Invoke-StudyStep 'Write paired test analysis' @($Verify, 'summary', '--output', $Confirm)
Invoke-StudyStep 'Run zero-shot transfer on every 200- and 400-customer instance' @($Verify, 'transfer',
    '--output', $Confirm, '--workers', $Workers)
while ($ColdJob.State -in @('NotStarted', 'Running')) {
    Wait-Job -Job $ColdJob -Timeout 30 | Out-Null
    Receive-Job -Job $ColdJob
}
Receive-Job -Job $ColdJob
if ($ColdJob.State -ne 'Completed') { throw "Cold reproduction ended in state $($ColdJob.State)" }
Invoke-StudyStep 'Write joint test and transfer analysis' @($Verify, 'summary', '--output', $Confirm)
