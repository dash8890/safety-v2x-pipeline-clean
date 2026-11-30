param(
    [switch]$SkipDemos,
    [switch]$SkipTrain,
    [int[]]$Seeds = @(1101,1102,1103,1104,1105)
)
# Regenerate remote-capable BC demos with workflow_fresh_expert, then retrain BC.
# Writes demos to outputs/p3_bc_dataset_v6 and checkpoint to drl/outputs/fresh_candidate_bc.json
# (previous degenerate checkpoint is copied to fresh_candidate_bc.degenerate.json once).
$ErrorActionPreference = 'Stop'
$root   = 'C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python = 'C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$matlab = 'C:\Program Files\MATLAB\R2026a\bin\matlab.exe'
$outDir = Join-Path $root 'outputs\p3_bc_dataset_v6'
$cfg    = Join-Path $root 'config\p3_bc_selected.json'
$bcOut  = Join-Path $root 'drl\outputs\fresh_candidate_bc.json'
$bcBak  = Join-Path $root 'drl\outputs\fresh_candidate_bc.degenerate.json'

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

if (-not $SkipDemos) {
    foreach ($seed in $Seeds) {
        $seedDir = Join-Path $outDir "seed$seed"
        if (Test-Path (Join-Path $seedDir 'COMPLETE.mat')) {
            Write-Output "seed $seed already complete, skipping"
            continue
        }
        Write-Output "Collecting remote-capable demos: seed $seed ..."
        $rootFwd = $root.Replace('\','/')
        $seedFwd = $seedDir.Replace('\','/')
        $cfgFwd  = $cfg.Replace('\','/')
        $log = Join-Path $outDir "seed${seed}_matlab.log"
        & $matlab -batch "addpath(genpath('$rootFwd')); runR3PilotCase('$seedFwd','workflow_fresh_expert',$seed,'config','$cfgFwd','cpu_offered_load',0.85);" *> $log
        if ($LASTEXITCODE -ne 0) { throw "MATLAB failed for seed $seed (exit $LASTEXITCODE)" }
        $summaryPath = Join-Path $seedDir 'workflow_v2\summary.json'
        if (-not (Test-Path $summaryPath)) { throw "Missing summary for seed $seed" }
        $summary = Get-Content $summaryPath | ConvertFrom-Json
        Write-Output ("seed {0} done: TU={1} remote_stages={2}" -f $seed, $summary.total_value, $summary.n_remote_stages_done)
        if ([int]$summary.n_remote_stages_done -le 0) {
            throw "seed $seed produced zero remote stages — expert is not remote-capable"
        }
    }
    Write-Output "All demo seeds complete."
}

$demoFiles = @(Get-ChildItem $outDir -Recurse -Filter 'fresh_demos.json' -ErrorAction SilentlyContinue)
if ($demoFiles.Count -eq 0) { throw "No fresh_demos.json found in $outDir" }
Write-Output "Found $($demoFiles.Count) demo file(s)."

$check = & $python -c @"
import json, collections
from pathlib import Path
root = Path(r'$($outDir.Replace('\','\\'))')
kinds = collections.Counter(); n = 0; remotes = 0; dims = set()
for p in root.glob('**/fresh_demos.json'):
    demos = json.loads(p.read_text(encoding='utf-8'))
    for d in demos:
        n += 1
        x = d['candidate_features']
        dims.add(len(x[0]) if x else -1)
        kind = str(d.get('kind',''))
        kinds[kind] += 1
        if kind == 'REQUEST_REMOTE_COMMIT':
            remotes += 1
print(json.dumps({'examples': n, 'dims': sorted(dims), 'remote': remotes, 'kinds': dict(kinds)}))
if n < 150:
    raise SystemExit(f'need >=150 demos, got {n}')
if remotes <= 0:
    raise SystemExit('need REQUEST_REMOTE_COMMIT demos > 0')
if dims != {16}:
    raise SystemExit(f'expected feature dim 16, got {dims}')
"@
if ($LASTEXITCODE -ne 0) { throw "Demo QA failed: $check" }
Write-Output "Demo QA: $check"

if ($SkipTrain) {
    Write-Output "SkipTrain set; leaving checkpoint untouched."
    return
}

if ((Test-Path $bcOut) -and -not (Test-Path $bcBak)) {
    Copy-Item $bcOut $bcBak -Force
    Write-Output "Backed up degenerate BC to $bcBak"
}

Write-Output "Training BC checkpoint from p3_bc_dataset_v6..."
$env:FRESH_BC_DATA = $outDir
$bcScript = Join-Path $root 'drl\train_fresh_candidate_bc.py'
& $python $bcScript
if ($LASTEXITCODE -ne 0) { throw "BC training failed" }
Write-Output "BC checkpoint written to $bcOut"
Write-Output "Next: runP4CheckpointSeedSweep(..., label='bc') on seeds 1301/1302"
