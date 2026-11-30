param(
    [int[]]$CollectSeeds = @(1501..1520),
    [switch]$SkipCollect,
    [switch]$SkipTrain,
    [switch]$SkipEval
)
# Diagnostic B: exploratory dataset from valid BC + offline CQL/DDQN probe.
# Pass = greedy policy > BC on headroom seeds {1301,1303} with remote > 0.
# Fail = stop DRL claims; publish BC + ceiling analysis. No Run23.
$ErrorActionPreference = 'Stop'
$root   = 'C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python = 'C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$matlab = 'C:\Program Files\MATLAB\R2026a\bin\matlab.exe'
$bc     = Join-Path $root 'drl\outputs\fresh_candidate_bc.json'
$out    = Join-Path $root 'outputs\diag_b_exploratory'
$train  = Join-Path $out 'offline_train'
$evalOut= Join-Path $out 'eval_headroom'
New-Item -ItemType Directory -Force -Path $out, $train, $evalOut | Out-Null

$rootFwd = $root.Replace('\','/')
$outFwd  = $out.Replace('\','/')
$bcFwd   = $bc.Replace('\','/')
$seedLit = ($CollectSeeds -join ' ')

if (-not $SkipCollect) {
    Write-Output "Diag B: collecting exploratory rollouts seeds $($CollectSeeds[0])-$($CollectSeeds[-1])..."
    $log = Join-Path $out 'collect_matlab.log'
    & $matlab -batch "addpath(genpath('$rootFwd')); runDiagBExploratoryCollect('$outFwd','$bcFwd',[$seedLit],'epsilon',0.15,'coverage_rate',0.55);" *> $log
    if ($LASTEXITCODE -ne 0) { throw "Collect failed exit=$LASTEXITCODE; see $log" }
    if (-not (Test-Path (Join-Path $out 'collect_manifest.json'))) { throw 'Missing collect_manifest.json' }
    Write-Output 'Collect done.'
}

# QA: remote coverage must stay alive under exploration
$qa = & $python -c @"
import json
from pathlib import Path
root = Path(r'$($out.Replace('\','\\'))')
traces = list(root.glob('seed*/workflow_v2/fresh_trace.json'))
rem = 0; n = 0
for p in traces:
    for d in json.loads(p.read_text(encoding='utf-8')):
        n += 1
        if str(d.get('kind','')) == 'REQUEST_REMOTE_COMMIT':
            rem += 1
print(json.dumps({'traces': len(traces), 'decisions': n, 'remote_decisions': rem}))
if len(traces) < 5:
    raise SystemExit('need >=5 exploratory traces')
if rem <= 0:
    raise SystemExit('exploration wiped REQUEST_REMOTE_COMMIT — abort')
"@
if ($LASTEXITCODE -ne 0) { throw "Exploratory QA failed: $qa" }
Write-Output "Exploratory QA: $qa"

# Mix BC expert traces (support) + exploratory traces into one replay source view
$mix = Join-Path $out 'mix_sources'
New-Item -ItemType Directory -Force -Path $mix | Out-Null
$bcData = Join-Path $root 'outputs\p3_bc_dataset_v6'
# Junctions/copies via python to avoid long path issues
& $python -c @"
import shutil
from pathlib import Path
mix = Path(r'$($mix.Replace('\','\\'))')
bc = Path(r'$($bcData.Replace('\','\\'))')
exp = Path(r'$($out.Replace('\','\\'))')
# Fresh layout: mix/bc_seedXXXX and mix/exp_seedYYYY pointing at workflow_v2 trees
for src_root, prefix in [(bc, 'bc'), (exp, 'exp')]:
    for p in src_root.glob('seed*/workflow_v2/fresh_trace.json'):
        seed = p.parent.parent.name
        dest = mix / f'{prefix}_{seed}' / 'workflow_v2'
        dest.mkdir(parents=True, exist_ok=True)
        for name in ('fresh_trace.json', 'events.csv', 'summary.json'):
            s = p.parent / name
            if s.is_file():
                shutil.copy2(s, dest / name)
print('mix ready', len(list(mix.glob('**/fresh_trace.json'))))
"@

$replay = Join-Path $train 'replay.npz'
if (-not $SkipTrain) {
    Write-Output 'Building PBRS replay from BC+exploratory mix...'
    & $python (Join-Path $root 'drl\build_fresh_p4_replay.py') `
        --source $mix --output $replay --pbrs
    if ($LASTEXITCODE -ne 0) { throw 'replay build failed' }

    Write-Output 'Offline DDQN+CQL from BC init...'
    $policy = Join-Path $train 'policy.json'
    $report = Join-Path $train 'train_report.json'
    & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
        --replay $replay `
        --init $bc `
        --output $policy `
        --report $report `
        --checkpoint-dir $train `
        --epochs 120 `
        --total-updates 240 `
        --global-update-start 0 `
        --bc-weight 0.0 `
        --cql-alpha 0.1 `
        --seed 42
    if ($LASTEXITCODE -ne 0) { throw 'offline train failed' }
    Write-Output "Wrote $policy"
}

if (-not $SkipEval) {
    $policy = Join-Path $train 'policy.json'
    if (-not (Test-Path $policy)) { throw "Missing policy $policy" }
    Write-Output 'Evaluating offline policy on headroom seeds...'
    $evalFwd = $evalOut.Replace('\','/')
    $polFwd  = $policy.Replace('\','/')
    $log = Join-Path $out 'eval_matlab.log'
    & $matlab -batch "addpath(genpath('$rootFwd')); runP4CheckpointSeedSweep('$evalFwd','$polFwd',[1301 1302 1303 1310],'diag_b');" *> $log
    if ($LASTEXITCODE -ne 0) { throw "Eval failed; see $log" }
    Get-Content (Join-Path $evalOut 'seed_sweep_results.json') -Raw
}

Write-Output 'Diagnostic B probe finished.'
