param(
  [ValidateRange(1,99)][int]$RunId = 23,
  [switch]$UsePbrs
)
# Floor-guarded online fine-tune from Run17 B12.
# Init = Run17 (not BC). Explore = light epsilon, no coverage scramble.
# After every optimizer block: greedy headroom floor on {1301,1303}.
# Fail floor => revert $weights to last_good (start = Run17).
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_corrected_run{0:D2}' -f $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$initWeights=Join-Path $root 'outputs\p4_corrected_run17\training\update12\policy.json'
$bcBaseline=@{ '1301'=19; '1303'=13 }
$floorMargin=1
$minRemotePerSeed=1
$script:weights=$initWeights
$script:lastGood=$initWeights
$workerRoot=Join-Path $runRoot 'worker'
$worker=$null
$totalUpdates=480
$rng=[System.Random]::new($RunId * 7919)
$rolloutSeeds=[int[]](83001..83060)
for($i=$rolloutSeeds.Length-1;$i -gt 0;$i--){$j=$rng.Next($i+1);$tmp=$rolloutSeeds[$i];$rolloutSeeds[$i]=$rolloutSeeds[$j];$rolloutSeeds[$j]=$tmp}

if(-not (Test-Path $initWeights)){ throw "Run17 init missing: $initWeights" }
New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'floor')|Out-Null

function Write-Timing([string]$kind,[int]$id,[double]$seconds) {
 [pscustomobject]@{utc=(Get-Date).ToUniversalTime().ToString('o');kind=$kind;id=$id;seconds=$seconds}|ConvertTo-Json -Compress|Add-Content (Join-Path $runRoot 'timings.jsonl')
}
function Write-FloorLog($obj) {
 $obj | ConvertTo-Json -Compress | Add-Content (Join-Path $runRoot 'floor_decisions.jsonl')
}
function Start-Worker {
 New-Item -ItemType Directory -Force -Path $workerRoot|Out-Null
 $pidFile=Join-Path $workerRoot 'worker.pid'
 if(Test-Path $pidFile){
  $oldPid=[int](Get-Content $pidFile -Raw)
  Stop-Process -Id $oldPid -Force -ErrorAction SilentlyContinue
  Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
 }
 Remove-Item -LiteralPath (Join-Path $workerRoot 'READY') -Force -ErrorAction SilentlyContinue
 Remove-Item -LiteralPath (Join-Path $workerRoot 'STOP') -Force -ErrorAction SilentlyContinue
 Remove-Item -LiteralPath (Join-Path $workerRoot 'job.json') -Force -ErrorAction SilentlyContinue
 Get-ChildItem $workerRoot -Filter 'failed_*.json' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
 $ready=Join-Path $workerRoot 'READY'
 $wrapper=Join-Path $root 'run_p4_matlab_worker.ps1'
 $script:worker=Start-Process -FilePath 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',$wrapper,'-RunName',$runName,'-WorkerRoot',$workerRoot) -WindowStyle Hidden -RedirectStandardOutput (Join-Path $workerRoot 'matlab.log') -RedirectStandardError (Join-Path $workerRoot 'matlab.error.log') -PassThru
 $script:worker.Id | Set-Content $pidFile
 $deadline=(Get-Date).AddMinutes(3); while(!(Test-Path $ready)){if((Get-Date)-gt $deadline){throw 'MATLAB worker not ready'};Start-Sleep -Milliseconds 250}
}
function Invoke-Rollout([int]$rollout,[int]$maxRetries=3) {
 $done=Join-Path $workerRoot ('done_{0:D3}.json' -f $rollout)
 $failed=Join-Path $workerRoot ('failed_{0:D3}.json' -f $rollout)
 for($attempt=1;$attempt -le $maxRetries;$attempt++){
  Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
  $perRolloutSeedBase=$rolloutSeeds[$rollout-1]-$rollout
  $job=@{
    rollout_id=$rollout
    weights_json=$script:weights.Replace('\','/')
    seed_base=$perRolloutSeedBase
    explore_profile='light_epsilon'
  } | ConvertTo-Json -Compress
  $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
  Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
  $watch=[System.Diagnostics.Stopwatch]::StartNew()
  $ok=$false
  while($true){
   if(Test-Path $done){$ok=$true;break}
   if(Test-Path $failed){
    Write-Output ("Run {0}: rollout {1} attempt {2} failed: {3}" -f $RunId,$rollout,$attempt,(Get-Content $failed -Raw))
    if($script:worker.HasExited){Start-Worker}
    break
   }
   if($script:worker.HasExited){ Start-Worker; break }
   Start-Sleep -Milliseconds 200
  }
  if($ok){
   $watch.Stop(); Write-Timing 'training_rollout' $rollout $watch.Elapsed.TotalSeconds
   & $python (Join-Path $root 'drl\build_online80_ledger.py') '--source' (Join-Path $runRoot 'rollouts') '--output' (Join-Path $runRoot 'rollout_ledger.json')
   if($LASTEXITCODE -ne 0){throw "ledger failed after rollout $rollout"}
   return
  }
 }
 throw "WiLab rollout $rollout failed after $maxRetries attempts"
}
function Invoke-FloorCheck([int]$block,[string]$candidatePolicy) {
 $tag=('floor_{0:D2}' -f $block)
 $done=Join-Path $workerRoot ("done_$tag.json")
 $failed=Join-Path $workerRoot ("failed_$tag.json")
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $job=@{kind='floor_validation';block=$block;weights_json=$candidatePolicy.Replace('\','/')}|ConvertTo-Json -Compress
 $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
 Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 while(!(Test-Path $done)){
  if(Test-Path $failed){ throw "floor validation block $block failed: $(Get-Content $failed -Raw)" }
  if($script:worker.HasExited){ throw "worker exited during floor $block" }
  Start-Sleep -Milliseconds 200
 }
 $watch.Stop(); Write-Timing 'floor_validation' $block $watch.Elapsed.TotalSeconds
 $resPath=Join-Path $runRoot ("floor\block{0:D2}\floor_results.json" -f $block)
 if(-not (Test-Path $resPath)){ throw "missing floor results $resPath" }
 $res=Get-Content $resPath -Raw | ConvertFrom-Json
 $pass=$true; $reasons=@()
 foreach($row in $res.results){
  $seed=[int]$row.seed
  $bc=$bcBaseline["$seed"]
  if([double]$row.tu -lt ($bc - $floorMargin)){
   $pass=$false; $reasons += ("seed{0}_tu={1}<bc{2}-margin" -f $seed,$row.tu,$bc)
  }
  if([double]$row.n_remote -lt $minRemotePerSeed){
   $pass=$false; $reasons += ("seed{0}_remote={1}" -f $seed,$row.n_remote)
  }
 }
 return @{pass=$pass; mean_tu=[double]$res.mean_tu; mean_remote=[double]$res.mean_remote; reasons=$reasons; results=$res.results}
}
function Invoke-Update([int]$update,[int]$epochs) {
 $updateRoot=Join-Path $runRoot ("training\update{0:D2}" -f $update)
 New-Item -ItemType Directory -Force -Path $updateRoot|Out-Null
 $replay=Join-Path $updateRoot 'replay.npz'
 $policy=Join-Path $updateRoot 'policy.json'
 $report=Join-Path $updateRoot 'optimizer_updates.json'
 $checkpoints=Join-Path $updateRoot 'optimizer_checkpoints'
 Copy-Item -LiteralPath $script:weights -Destination (Join-Path $updateRoot 'input_policy.json') -Force
 $globalUpdateStart = ($update - 1) * 40
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 $replayArgs=@('--source',(Join-Path $runRoot 'rollouts'),'--output',$replay)
 if($UsePbrs){ $replayArgs+='--pbrs' }
 & $python (Join-Path $root 'drl\build_fresh_p4_replay.py') @replayArgs
 if($LASTEXITCODE -ne 0){ throw "replay build failed at update $update" }
 & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
   '--seed' (100000*$RunId+$update) '--replay' $replay '--init' $script:weights `
   '--output' $policy '--report' $report '--checkpoint-dir' $checkpoints `
   '--checkpoint-every' $epochs '--epochs' $epochs `
   '--global-update-start' $globalUpdateStart '--total-updates' $totalUpdates `
   '--bc-weight' '0.0' '--cql-alpha' '0.0'
 if($LASTEXITCODE -ne 0){ throw "DDQN update $update failed" }
 $watch.Stop(); Write-Timing 'optimizer_block' $update $watch.Elapsed.TotalSeconds

 Copy-Item -LiteralPath $policy -Destination (Join-Path $updateRoot 'policy_candidate.json') -Force
 $floor=Invoke-FloorCheck $update $policy
 if($floor.pass){
  $script:weights=$policy
  $script:lastGood=$policy
  Copy-Item -LiteralPath $policy -Destination (Join-Path $updateRoot 'policy_accepted.json') -Force
  Write-Output ("Run {0}: block {1} FLOOR PASS mean_tu={2} mean_remote={3} -> accept" -f $RunId,$update,$floor.mean_tu,$floor.mean_remote)
  Write-FloorLog @{block=$update; decision='accept'; mean_tu=$floor.mean_tu; mean_remote=$floor.mean_remote; policy=$policy}
 } else {
  Copy-Item -LiteralPath $policy -Destination (Join-Path $updateRoot 'policy_rejected.json') -Force
  Copy-Item -LiteralPath $script:lastGood -Destination $policy -Force
  Copy-Item -LiteralPath $script:lastGood -Destination (Join-Path $updateRoot 'policy_accepted.json') -Force
  $script:weights=$script:lastGood
  Write-Output ("Run {0}: block {1} FLOOR FAIL mean_tu={2} reasons={3} -> revert to last_good" -f $RunId,$update,$floor.mean_tu,($floor.reasons -join ';'))
  Write-FloorLog @{block=$update; decision='revert'; mean_tu=$floor.mean_tu; mean_remote=$floor.mean_remote; reasons=$floor.reasons; candidate=(Join-Path $updateRoot 'policy_rejected.json'); last_good=$script:lastGood}
 }
 # Legacy fixed probes at milestones (diagnostics only; policy.json is accepted).
 if($update -in @(4,8,12)){
  $tag=('validation_{0:D2}' -f $update)
  $done=Join-Path $workerRoot ("done_$tag.json"); $failed=Join-Path $workerRoot ("failed_$tag.json")
  Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
  $job=@{kind='validation';block=$update}|ConvertTo-Json -Compress
  $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
  Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
  while(!(Test-Path $done)){
   if(Test-Path $failed){ Write-Output ("warning: milestone validation $update failed: $(Get-Content $failed -Raw)"); break }
   if($script:worker.HasExited){ Write-Output "warning: worker exited during milestone validation"; break }
   Start-Sleep -Milliseconds 200
  }
 }
}

@{architecture='dueling_ddqn';executor='persistent_matlab_worker';run_id=$RunId;
  campaign='floor_online_run17';init_weights=$initWeights;
  explore_profile='light_epsilon';epsilon=0.05;coverage_rate=0;
  floor_seeds=@(1301,1303);bc_baseline=$bcBaseline;floor_margin=$floorMargin;
  min_remote_per_seed=$minRemotePerSeed;pbrs=[bool]$UsePbrs;cql_alpha=0.0;
  training_rollouts=60;optimizer_updates=480}|ConvertTo-Json -Depth 5|
  Set-Content (Join-Path $runRoot 'run_manifest.json')

# No stagger for single run
$resumeBlock=0; $resumeRollout=0
for($b=12;$b -ge 1;$b--){
 $pol=Join-Path $runRoot ("training\update{0:D2}\policy.json" -f $b)
 $acc=Join-Path $runRoot ("training\update{0:D2}\policy_accepted.json" -f $b)
 if(Test-Path $acc){ $resumeBlock=$b; $script:weights=$acc; $script:lastGood=$acc; break }
 if(Test-Path $pol){ $resumeBlock=$b; $script:weights=$pol; $script:lastGood=$pol; break }
}
if($resumeBlock -gt 0){ $resumeRollout=$resumeBlock*5 }
$rolloutDir=Join-Path $runRoot 'rollouts'
if(Test-Path $rolloutDir){
 for($r=$resumeRollout+1;$r -le 60;$r++){
  if(Test-Path (Join-Path $rolloutDir ("rollout{0:D3}\COMPLETE.mat" -f $r))){ $resumeRollout=$r } else { break }
 }
}
if($resumeRollout -gt 0 -or $resumeBlock -gt 0){
 Write-Output ("RESUME run {0}: block={1} rollout={2} weights={3}" -f $RunId,$resumeBlock,$resumeRollout,$script:weights)
}

try {
 Start-Worker
 # Baseline floor at block 0 with Run17 init
 Write-Output 'Floor baseline (block 0) on Run17 init...'
 $base=Invoke-FloorCheck 0 $script:weights
 Write-Output ("Run17 baseline headroom mean_tu={0} mean_remote={1} pass={2}" -f $base.mean_tu,$base.mean_remote,$base.pass)
 Write-FloorLog @{block=0; decision='baseline'; mean_tu=$base.mean_tu; mean_remote=$base.mean_remote; pass=$base.pass}
 if(-not $base.pass){
  Write-Output 'WARNING: Run17 init failed its own headroom floor; continuing anyway (margin may be tight on 1301).'
 }

 for($rollout=1;$rollout -le 60;$rollout++){
  if($rollout -le $resumeRollout){
   if(($rollout%5)-eq 0){
    $block=[int]($rollout/5)
    if($block -le $resumeBlock){ continue }
    Invoke-Update $block 40
   }
   continue
  }
  Invoke-Rollout $rollout
  if(($rollout%5)-eq 0){
   $block=[int]($rollout/5)
   Invoke-Update $block 40
  }
 }
 & $python (Join-Path $root 'drl\evaluate_dueling_convergence.py') '--run-root' $runRoot '--output' (Join-Path $runRoot 'convergence_diagnostics.json')
 if($LASTEXITCODE -ne 0){ Write-Output 'warning: convergence diagnostics failed' }
} finally {
 New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP')|Out-Null
 if($script:worker){ $script:worker.WaitForExit(15000)|Out-Null; if(-not $script:worker.HasExited){ Stop-Process -Id $script:worker.Id -Force } }
}
Write-Output ("Run {0} floor-online finished. last_good={1}" -f $RunId,$script:lastGood)
