param(
    [string]$Study = 'outputs/gprt_paired_subtree',
    [string]$Previous = 'outputs/gprt_vs_gp_validation',
    [int]$Workers = 6
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$Python = '.venv/Scripts/python.exe'
$Train = 'scripts/compare_drone_gp_gprt.py'
$Verify = 'scripts/verify_drone_gp_gprt.py'
$Spatial = 'scripts/verify_paired_subtree.py'
$Pilot = Join-Path $Study 'pilot'
$Confirm = Join-Path $Study 'confirmation'
$PreviousConfirm = Join-Path $Previous '03_confirmation'

function Invoke-Phase([string]$Label, [string[]]$Arguments) {
    Write-Output "$(Get-Date -Format s) $Label"
    & $Python -u @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Label exited with code $LASTEXITCODE" }
}

Invoke-Phase 'Seal synthetic spatial holdout' @($Spatial, 'seal_geometry', '--output', $Study)
Invoke-Phase 'Run paired subtree pilot' @($Train, '--output', $Pilot, '--seeds', '83', '84', '--arms',
    'gp_paired_subtree', 'gprt_paired_subtree', 'gprt_paired_margin', '--workers', $Workers,
    '--memo-from', (Join-Path $Previous '01_selector_elites'),
    '--memo-from', (Join-Path $Previous '02_training_variants'), '--memo-from', (Join-Path $Previous '02_archive_reuse'))
Invoke-Phase 'Select using pilot validation only' @($Spatial, 'prepare', '--output', $Study, '--pilot', $Pilot,
    '--previous', $PreviousConfirm)
Invoke-Phase 'Complete the six locked 32-cycle confirmation pairs per fold' @($Train, '--output', $Confirm,
    '--plan', (Join-Path $Confirm 'selection_plan.json'), '--workers', $Workers, '--memo-from', $PreviousConfirm)
Invoke-Phase 'Freeze and verify all selected policies' @($Verify, 'freeze', '--output', $Confirm)
$ColdJob = Start-Job -WorkingDirectory (Get-Location).Path -ArgumentList $Python, $Verify, $Confirm -ScriptBlock {
    param($ProjectPython, $Verifier, $Directory)
    & $ProjectPython -u $Verifier reproduce --output $Directory
    if ($LASTEXITCODE -ne 0) { throw "Cold reproduction exited with code $LASTEXITCODE" }
}
foreach ($Part in 'validation', 'test', 'transfer') {
    Invoke-Phase "Audited benchmark $Part" @($Verify, $Part, '--output', $Confirm, '--workers', $Workers)
}
Invoke-Phase 'Replay on the sealed spatial holdout and transfer sets' @($Spatial, 'replay_geometry',
    '--output', $Study, '--workers', $Workers)
while ($ColdJob.State -in @('NotStarted', 'Running')) {
    Wait-Job -Job $ColdJob -Timeout 30 | Out-Null
    Receive-Job -Job $ColdJob
}
Receive-Job -Job $ColdJob
if ($ColdJob.State -ne 'Completed') { throw "Cold reproduction ended in state $($ColdJob.State)" }
Invoke-Phase 'Summarize verified benchmark outcomes' @($Verify, 'summary', '--output', $Confirm)
Invoke-Phase 'Reproduce one locked policy per new variant' @($Spatial, 'reproduce_new', '--output', $Study)
Invoke-Phase 'Check dataset pairing and output integrity' @($Spatial, 'audit', '--output', $Study)
