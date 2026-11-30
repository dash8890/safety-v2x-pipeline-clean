param(
  [ValidateRange(1,99)][int]$RunId = 26
)
# Run17-lineage climb + late stability (9h plan):
#   - BC init, bc-weight=0, NO PBRS (matches the only recipe that beat climb seeds)
#   - explore = anneal_coverage (Run17 default; NOT light_epsilon)
#   - monitor/kill on climb pair {1301,1302} (Run17 validation pair)
#   - early kill if regress vs B0 (BC greedy)
#   - blocks 9-12: fewer epochs (stability phase for action agreement)
#   - full 60 rollouts + convergence diagnostics
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_corrected_run{0:D2}' -f $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$script:weights=Join-Path $root 'drl\outputs\fresh_candidate_bc.json'
$climbSeeds=@(1301,1302)
$workerRoot=Join-Path $runRoot 'worker'
$script:worker=$null
$totalUpdates=480
$maxRollouts=60
$rng=[System.Random]::new($RunId * 7919)
$rolloutSeeds=[int[]](83001..83060)
for($i=$rolloutSeeds.Length-1;$i -gt 0;$i--){$j=$rng.Next($i+1);$tmp=$rolloutSeeds[$i];$rolloutSeeds[$i]=$rolloutSeeds[$j];$rolloutSeeds[$j]=$tmp}

if(-not (Test-Path $script:weights)){ throw "BC checkpoint missing: $($script:weights)" }
New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'monitor')|Out-Null

function Write-Timing([string]$kind,[int]$id,[double]$seconds) {
 [pscustomobject]@{utc=(Get-Date).ToUniversalTime().ToString('o');kind=$kind;id=$id;seconds=$seconds}|ConvertTo-Json -Compress|Add-Content (Join-Path $runRoot 'timings.jsonl')
}
function Write-Monitor($obj) {
 $obj | ConvertTo-Json -Compress | Add-Content (Join-Path $runRoot 'climb_monitor.jsonl')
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
  # anneal_coverage = Run17 default (omit explore_profile → worker default)
  $job=@{
    rollout_id=$rollout
    weights_json=$script:weights.Replace('\','/')
    seed_base=$perRolloutSeedBase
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
   & $python (Join-Path $root 'drl\build_online80_ledger.py') '--source' (Join-Path $runRoot 'rollouts') '--output' (Join-Path $runRoot 'rollout_ledger.json') *> $null
   if($LASTEXITCODE -ne 0){throw "ledger failed after rollout $rollout"}
   return
  }
 }
 throw "WiLab rollout $rollout failed after $maxRetries attempts"
}
function Invoke-ClimbMonitor([int]$block,[string]$policyPath) {
 $tag=('floor_{0:D2}' -f $block)
 $done=Join-Path $workerRoot ("done_$tag.json")
 $failed=Join-Path $workerRoot ("failed_$tag.json")
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $job=@{kind='floor_validation';block=$block;weights_json=$policyPath.Replace('\','/');seeds=$climbSeeds}|ConvertTo-Json -Compress
 $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
 Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 while(!(Test-Path $done)){
  if(Test-Path $failed){ throw "climb monitor block $block failed: $(Get-Content $failed -Raw)" }
  if($script:worker.HasExited){ throw "worker exited during climb monitor $block" }
  Start-Sleep -Milliseconds 200
 }
 $watch.Stop(); Write-Timing 'climb_monitor' $block $watch.Elapsed.TotalSeconds
 $resPath=Join-Path $runRoot ("floor\block{0:D2}\floor_results.json" -f $block)
 if(-not (Test-Path $resPath)){ throw "missing climb results $resPath" }
 $monDir=Join-Path $runRoot ("monitor\block{0:D2}" -f $block)
 New-Item -ItemType Directory -Force -Path $monDir | Out-Null
 Copy-Item $resPath (Join-Path $monDir 'climb_results.json') -Force
 $res=Get-Content $resPath -Raw | ConvertFrom-Json
 $per=@{}
 foreach($row in $res.results){ $per["$($row.seed)"]=[double]$row.tu }
 $mean=[double]$res.mean_tu
 $remote=[double]$res.mean_remote
 Write-Monitor @{block=$block; mean_tu=$mean; mean_remote=$remote; tu_1301=$per['1301']; tu_1302=$per['1302']; policy=$policyPath}
 Write-Output ("Run {0}: climb B{1} mean={2} (1301={3},1302={4}) remote={5}" -f $RunId,$block,$mean,$per['1301'],$per['1302'],$remote)
 return @{mean=$mean; remote=$remote; per=$per}
}
function Read-ValidationClimb([int]$block) {
 $per=@{}
 foreach($seed in $climbSeeds){
  $sum=Join-Path $runRoot ("validation\block{0:D2}\seed{1}\workflow_v2\summary.json" -f $block,$seed)
  if(-not (Test-Path $sum)){ throw "missing validation summary $sum" }
  $j=Get-Content $sum -Raw | ConvertFrom-Json
  $per["$seed"]=[double]$j.total_value
 }
 $mean=($per['1301']+$per['1302'])/2.0
 $obj=@{block=$block; mean_tu=$mean; tu_1301=$per['1301']; tu_1302=$per['1302']; source='validation'}
 Write-Monitor $obj
 Write-Output ("Run {0}: validation B{1} mean={2} (1301={3},1302={4})" -f $RunId,$block,$mean,$per['1301'],$per['1302'])
 return @{mean=$mean; per=$per}
}
function Invoke-Validation([int]$block) {
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 $tag=('validation_{0:D2}' -f $block)
 $done=Join-Path $workerRoot ('done_'+$tag+'.json')
 $failed=Join-Path $workerRoot ('failed_'+$tag+'.json')
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $job=@{kind='validation';block=$block}|ConvertTo-Json -Compress
 $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
 Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
 while(!(Test-Path $done)){
  if(Test-Path $failed){ throw "validation block $block failed: $(Get-Content $failed -Raw)" }
  if($script:worker.HasExited){ throw "worker exited during validation $block" }
  Start-Sleep -Milliseconds 200
 }
 $watch.Stop(); Write-Timing 'block_validation' $block $watch.Elapsed.TotalSeconds
}
function Invoke-Update([int]$update,[int]$epochs,[bool]$validate) {
 $updateRoot=Join-Path $runRoot ("training\update{0:D2}" -f $update)
 New-Item -ItemType Directory -Force -Path $updateRoot|Out-Null
 $replay=Join-Path $updateRoot 'replay.npz'
 $policy=Join-Path $updateRoot 'policy.json'
 $report=Join-Path $updateRoot 'optimizer_updates.json'
 $checkpoints=Join-Path $updateRoot 'optimizer_checkpoints'
 Copy-Item -LiteralPath $script:weights -Destination (Join-Path $updateRoot 'input_policy.json') -Force
 $globalUpdateStart = ($update - 1) * 40
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 $replayLog=Join-Path $updateRoot 'replay_build.log'
 $trainLog=Join-Path $updateRoot 'train.log'
 & $python (Join-Path $root 'drl\build_fresh_p4_replay.py') '--source' (Join-Path $runRoot 'rollouts') '--output' $replay *> $replayLog
 if($LASTEXITCODE -ne 0){ throw "replay build failed at update $update" }
 & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
   '--seed' (100000*$RunId+$update) '--replay' $replay '--init' $script:weights `
   '--output' $policy '--report' $report '--checkpoint-dir' $checkpoints `
   '--checkpoint-every' $epochs '--epochs' $epochs `
   '--global-update-start' $globalUpdateStart '--total-updates' $totalUpdates `
   '--bc-weight' '0.0' '--cql-alpha' '0.0' *> $trainLog
 if($LASTEXITCODE -ne 0){ throw "DDQN update $update failed" }
 $watch.Stop(); Write-Timing 'optimizer_block' $update $watch.Elapsed.TotalSeconds
 if($validate){ Invoke-Validation $update }
 $script:weights=$policy
 Write-Host ("Run {0}: update {1} epochs={2} wrote {3}" -f $RunId,$update,$epochs,$policy)
 return ,$policy
}
function Test-EarlyKill([hashtable]$b0,[hashtable]$cur,[int]$block) {
 $reasons=@()
 if($null -eq $cur){ return @{ok=$true; reasons=@()} }
 if($cur.ContainsKey('remote') -and $cur.remote -lt 1){ $reasons += 'remote_collapsed' }
 # B2: allow 1.0 TU noise; B4+: must not be below BC/B0 mean
 $tol = if($block -le 2){ 1.0 } else { 0.0 }
 if($cur.mean + 1e-9 -lt ($b0.mean - $tol)){
  $reasons += ("b{0}_mean={1}<b0_mean={2}-tol={3}" -f $block,$cur.mean,$b0.mean,$tol)
 }
 return @{ok=($reasons.Count -eq 0); reasons=$reasons}
}

@{architecture='dueling_ddqn';executor='persistent_matlab_worker';run_id=$RunId;
  campaign='run17_lineage_late_stability';
  init_weights=$script:weights; bc_weight=0.0; cql_alpha=0.0; pbrs=$false;
  explore_profile='anneal_coverage';
  climb_seeds=$climbSeeds;
  early_kill='B2: mean>=B0-1; B4+: mean>=B0; remote>0';
  late_stability='blocks 9-12 use 10 epochs (vs 40)';
  max_rollouts=$maxRollouts; optimizer_updates_nominal=$totalUpdates}|
  ConvertTo-Json -Depth 5 | Set-Content (Join-Path $runRoot 'run_manifest.json')

$resumeBlock=0; $resumeRollout=0
for($b=12;$b -ge 1;$b--){
 $pol=Join-Path $runRoot ("training\update{0:D2}\policy.json" -f $b)
 if(Test-Path $pol){ $resumeBlock=$b; $script:weights=$pol; break }
}
if($resumeBlock -gt 0){ $resumeRollout=$resumeBlock*5 }
$rolloutDir=Join-Path $runRoot 'rollouts'
if(Test-Path $rolloutDir){
 for($r=$resumeRollout+1;$r -le $maxRollouts;$r++){
  if(Test-Path (Join-Path $rolloutDir ("rollout{0:D3}\COMPLETE.mat" -f $r))){ $resumeRollout=$r } else { break }
 }
}
if($resumeRollout -gt 0 -or $resumeBlock -gt 0){
 Write-Output ("RESUME run {0}: block={1} rollout={2}" -f $RunId,$resumeBlock,$resumeRollout)
}

$b0=$null
try {
 Start-Worker
 Write-Output 'Climb B0 = greedy BC on {1301,1302}...'
 $b0=Invoke-ClimbMonitor 0 $script:weights
 Write-Monitor @{block=0; decision='b0_baseline'; mean_tu=$b0.mean}

 for($rollout=1;$rollout -le $maxRollouts;$rollout++){
  if($rollout -le $resumeRollout){
   if(($rollout%5)-eq 0){
    $block=[int]($rollout/5)
    if($block -le $resumeBlock){ continue }
    $epochs = if($block -ge 9){ 10 } else { 40 }
    $null=Invoke-Update $block $epochs ($block -in @(4,8,12))
    if($block -eq 2){
     $m=Invoke-ClimbMonitor $block $script:weights
     $gate=Test-EarlyKill $b0 $m $block
     if(-not $gate.ok){
      Set-Content (Join-Path $runRoot 'EARLY_KILL.txt') ($gate.reasons -join "`n")
      throw ("Early kill at B{0}: {1}" -f $block,($gate.reasons -join '; '))
     }
    }
    if($block -in @(4,8,12)){
     $m=Read-ValidationClimb $block
     if($block -eq 4){
      $gate=Test-EarlyKill $b0 $m $block
      if(-not $gate.ok){
       Set-Content (Join-Path $runRoot 'EARLY_KILL.txt') ($gate.reasons -join "`n")
       throw ("Early kill at B{0}: {1}" -f $block,($gate.reasons -join '; '))
      }
     }
    }
   }
   continue
  }
  Invoke-Rollout $rollout
  if(($rollout%5)-eq 0){
   $block=[int]($rollout/5)
   $epochs = if($block -ge 9){ 10 } else { 40 }
   $null=Invoke-Update $block $epochs ($block -in @(4,8,12))
   if($block -eq 2){
    $m=Invoke-ClimbMonitor $block $script:weights
    $gate=Test-EarlyKill $b0 $m $block
    Write-Monitor @{block=$block; decision=($(if($gate.ok){'continue'}else{'early_kill'})); reasons=$gate.reasons}
    if(-not $gate.ok){
     Set-Content (Join-Path $runRoot 'EARLY_KILL.txt') ($gate.reasons -join "`n")
     throw ("Early kill at B{0}: {1}" -f $block,($gate.reasons -join '; '))
    }
   }
   if($block -in @(4,8,12)){
    $m=Read-ValidationClimb $block
    if($block -eq 4){
     $gate=Test-EarlyKill $b0 $m $block
     Write-Monitor @{block=$block; decision=($(if($gate.ok){'continue'}else{'early_kill'})); reasons=$gate.reasons}
     if(-not $gate.ok){
      Set-Content (Join-Path $runRoot 'EARLY_KILL.txt') ($gate.reasons -join "`n")
      throw ("Early kill at B{0}: {1}" -f $block,($gate.reasons -join '; '))
     }
    }
   }
  }
 }
 & $python (Join-Path $root 'drl\evaluate_dueling_convergence.py') '--run-root' $runRoot '--output' (Join-Path $runRoot 'convergence_diagnostics.json')
 if($LASTEXITCODE -ne 0){ throw 'convergence diagnostics failed' }
} finally {
 New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP')|Out-Null
 if($script:worker){ $script:worker.WaitForExit(15000)|Out-Null; if(-not $script:worker.HasExited){ Stop-Process -Id $script:worker.Id -Force } }
}
Write-Output ("Run {0} finished. weights={1}" -f $RunId,$script:weights)
