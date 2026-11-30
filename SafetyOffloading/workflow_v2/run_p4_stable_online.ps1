param(
  [ValidateRange(1,99)][int]$RunId = 33,
  [int]$ProbeRollouts = 20,
  [int]$Epochs = 1,
  [double]$BcWeight = 1.0,
  [double]$AnchorWeight = 1.0,
  [double]$TdWeight = 0.01,
  [double]$LearningRate = 1e-5,
  [double]$MinAgreement = 0.90,
  [string]$InitWeights = '',
  [ValidateSet('light_epsilon','greedy')]$ExploreProfile = 'light_epsilon',
  [switch]$ContinueFull
)
# Multi-block online training under the first recipe that survived one-block sandboxes:
#   - true dueling BC warm start (not legacy net.* classifier)
#   - explore: light_epsilon (default) or greedy (no rollout noise)
#   - CE/BC retention + warm-start/prev-policy anchor
#   - tiny TD (classifier scores are not calibrated Q-values)
# Probe = 20 rollouts / 4 blocks with per-block greedy+agreement gates.
# -ContinueFull extends to 60 + convergence diagnostics.
# -InitWeights allows CE-lock / resume from a best checkpoint (e.g. Run34 update06).
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_corrected_run{0:D2}' -f $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$defaultInit=Join-Path $root 'drl\outputs\fresh_candidate_bc_dueling.json'
$script:weights= if($InitWeights){ $InitWeights } else { $defaultInit }
$script:exploreProfile=$ExploreProfile
$script:epsilon= if($ExploreProfile -eq 'greedy'){ 0.0 } else { 0.05 }
$bcTu=@{ '1301'=19.0; '1302'=29.0; '1303'=13.0 }
$climbSeeds=@(1301,1302,1303)
$workerRoot=Join-Path $runRoot 'worker'
$script:worker=$null
$totalUpdates=480
$maxRollouts= if($ContinueFull){60}else{$ProbeRollouts}
$rng=[System.Random]::new($RunId * 7919)
$rolloutSeeds=[int[]](83001..83060)
for($i=$rolloutSeeds.Length-1;$i -gt 0;$i--){$j=$rng.Next($i+1);$tmp=$rolloutSeeds[$i];$rolloutSeeds[$i]=$rolloutSeeds[$j];$rolloutSeeds[$j]=$tmp}

if(-not (Test-Path $script:weights)){ throw "missing dueling BC init: $($script:weights)" }
New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'monitor')|Out-Null
$script:prevPolicy=$script:weights
$script:b0=$null

function Write-Timing([string]$kind,[int]$id,[double]$seconds) {
 [pscustomobject]@{utc=(Get-Date).ToUniversalTime().ToString('o');kind=$kind;id=$id;seconds=$seconds}|ConvertTo-Json -Compress|Add-Content (Join-Path $runRoot 'timings.jsonl')
}
function Write-Monitor($obj) {
 $obj | ConvertTo-Json -Compress -Depth 6 | Add-Content (Join-Path $runRoot 'unified_monitor.jsonl')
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
 $deadline=(Get-Date).AddMinutes(3)
 while(!(Test-Path $ready)){ if((Get-Date)-gt $deadline){ throw 'MATLAB worker not ready' }; Start-Sleep -Milliseconds 250 }
}
function Invoke-Rollout([int]$rollout) {
 $done=Join-Path $workerRoot ('done_{0:D3}.json' -f $rollout)
 $failed=Join-Path $workerRoot ('failed_{0:D3}.json' -f $rollout)
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $perRolloutSeedBase=$rolloutSeeds[$rollout-1]-$rollout
 $job=@{
   rollout_id=$rollout
   weights_json=$script:weights.Replace('\','/')
   seed_base=$perRolloutSeedBase
   explore_profile=$script:exploreProfile
 } | ConvertTo-Json -Compress
 $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
 Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 while($true){
  if(Test-Path $done){ break }
  if(Test-Path $failed){ throw "rollout $rollout failed: $(Get-Content $failed -Raw)" }
  if($script:worker.HasExited){ throw "worker exited during rollout $rollout" }
  Start-Sleep -Milliseconds 200
 }
 $watch.Stop(); Write-Timing 'training_rollout' $rollout $watch.Elapsed.TotalSeconds
 & $python (Join-Path $root 'drl\build_online80_ledger.py') '--source' (Join-Path $runRoot 'rollouts') '--output' (Join-Path $runRoot 'rollout_ledger.json') *> $null
 if($LASTEXITCODE -ne 0){ throw "ledger failed after rollout $rollout" }
}
function Invoke-GreedyMonitor([int]$block,[string]$policyPath) {
 $tag=('floor_{0:D2}' -f $block)
 $done=Join-Path $workerRoot ("done_$tag.json")
 $failed=Join-Path $workerRoot ("failed_$tag.json")
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $job=@{kind='floor_validation';block=$block;weights_json=$policyPath.Replace('\','/');seeds=$climbSeeds}|ConvertTo-Json -Compress
 $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
 Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 while(!(Test-Path $done)){
  if(Test-Path $failed){ throw "greedy monitor block $block failed: $(Get-Content $failed -Raw)" }
  if($script:worker.HasExited){ throw "worker exited during greedy monitor $block" }
  Start-Sleep -Milliseconds 200
 }
 $watch.Stop(); Write-Timing 'greedy_monitor' $block $watch.Elapsed.TotalSeconds
 $resPath=Join-Path $runRoot ("floor\block{0:D2}\floor_results.json" -f $block)
 $monDir=Join-Path $runRoot ("monitor\block{0:D2}" -f $block)
 New-Item -ItemType Directory -Force -Path $monDir | Out-Null
 Copy-Item $resPath (Join-Path $monDir 'greedy_results.json') -Force
 $res=Get-Content $resPath -Raw | ConvertFrom-Json
 $per=@{}
 foreach($row in $res.results){ $per["$($row.seed)"]=[double]$row.tu }
 $mean=[double]$res.mean_tu
 $remote=[double]$res.mean_remote
 $geBc=($per['1301'] -ge $bcTu['1301']) -and ($per['1302'] -ge $bcTu['1302']) -and ($per['1303'] -ge $bcTu['1303'])
 Write-Host ("Run {0}: greedy B{1} mean={2} (1301={3},1302={4},1303={5}) remote={6} ge_bc={7}" -f $RunId,$block,$mean,$per['1301'],$per['1302'],$per['1303'],$remote,$geBc)
 return ,@{mean=$mean; remote=$remote; per=$per; ge_bc=$geBc}
}
function Invoke-CrossAgreement([string]$before,[string]$after,[int]$block) {
 $beforeDoc=Get-Content $before -Raw | ConvertFrom-Json
 if($beforeDoc.architecture -ne 'dueling_ddqn'){ return $null }
 $out=Join-Path $runRoot ("monitor\agreement_b{0:D2}.json" -f $block)
 & $python (Join-Path $root 'drl\compare_policy_agreement.py') '--before' $before '--after' $after '--output' $out *> (Join-Path $runRoot ("monitor\agreement_b{0:D2}.log" -f $block))
 if($LASTEXITCODE -ne 0){ throw "agreement probe failed at block $block" }
 $j=Get-Content $out -Raw | ConvertFrom-Json
 Write-Host ("Run {0}: cross-agreement B{1}={2:N3}" -f $RunId,$block,[double]$j.action_agreement)
 return [double]$j.action_agreement
}
function Invoke-Update([int]$block) {
 $updateRoot=Join-Path $runRoot ("training\update{0:D2}" -f $block)
 New-Item -ItemType Directory -Force -Path $updateRoot|Out-Null
 $replay=Join-Path $updateRoot 'replay.npz'
 $policy=Join-Path $updateRoot 'policy.json'
 $report=Join-Path $updateRoot 'optimizer_updates.json'
 $checkpoints=Join-Path $updateRoot 'optimizer_checkpoints'
 Copy-Item -LiteralPath $script:weights -Destination (Join-Path $updateRoot 'input_policy.json') -Force
 $globalUpdateStart = ($block - 1) * $Epochs
 & $python (Join-Path $root 'drl\build_fresh_p4_replay.py') '--source' (Join-Path $runRoot 'rollouts') '--output' $replay *> (Join-Path $updateRoot 'replay_build.log')
 if($LASTEXITCODE -ne 0){ throw "replay build failed at update $block" }
 # Anchor to previous block policy (dueling), not only the original BC.
 & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
   '--seed' (100000*$RunId+$block) '--replay' $replay '--init' $script:weights `
   '--output' $policy '--report' $report '--checkpoint-dir' $checkpoints `
   '--checkpoint-every' $Epochs '--epochs' $Epochs `
   '--global-update-start' $globalUpdateStart '--total-updates' $totalUpdates `
   '--bc-weight' "$BcWeight" '--anchor-policy' $script:prevPolicy '--anchor-weight' "$AnchorWeight" `
   '--td-weight' "$TdWeight" '--lr' "$LearningRate" '--cql-alpha' '0.0' *> (Join-Path $updateRoot 'train.log')
 if($LASTEXITCODE -ne 0){ throw "DDQN update $block failed" }
 $script:weights=$policy
 Write-Host ("Run {0}: update {1} wrote {2}" -f $RunId,$block,$policy)
 return ,$policy
}
function Test-BlockGate([hashtable]$b0,[hashtable]$cur,[Nullable[double]]$crossAgr,[int]$block) {
 $reasons=@()
 if($cur.remote -lt 1){ $reasons += 'remote_collapsed' }
 if($null -ne $crossAgr -and ($crossAgr + 1e-12 -lt $MinAgreement)){
  $reasons += ("cross_agreement={0}<{1}" -f $crossAgr,$MinAgreement)
 }
 $tol = if($block -le 2){ 1.0 } else { 0.5 }
 if($cur.mean + 1e-9 -lt ($b0.mean - $tol)){
  $reasons += ("mean={0}<b0={1}-tol={2}" -f $cur.mean,$b0.mean,$tol)
 }
 return @{ok=($reasons.Count -eq 0); reasons=$reasons}
}

@{architecture='dueling_ddqn';executor='persistent_matlab_worker';run_id=$RunId;
  campaign='stable_online_true_dueling_bc_tiny_td';
  init_weights=$script:weights; bc_weight=$BcWeight; anchor_weight=$AnchorWeight;
  td_weight=$TdWeight; lr=$LearningRate; epochs=$Epochs; cql_alpha=0.0; pbrs=$false;
  explore_profile=$script:exploreProfile; epsilon=$script:epsilon; coverage_rate=0;
  climb_seeds=$climbSeeds; bc_baseline=$bcTu;
  probe_rollouts=$ProbeRollouts; max_rollouts=$maxRollouts;
  gate='per block: remote>0, cross_agreement>=min, mean>=B0-tol';
  note='Built only after CE-only and tiny-TD one-block sandboxes both passed'}|
  ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runRoot 'run_manifest.json')

$resumeBlock=0; $resumeRollout=0
for($b=12;$b -ge 1;$b--){
 $upd=Join-Path $runRoot ("training\update{0:D2}" -f $b)
 $pol=Join-Path $upd 'policy.json'
 if((Test-Path $pol) -and -not (Test-Path (Join-Path $upd 'REJECTED.txt'))){
  $resumeBlock=$b; $script:weights=$pol; break
 }
}
if($resumeBlock -gt 0){
 $resumeRollout=$resumeBlock*5
 # Anchor/agreement must compare against the *current* deployed policy, not the previous block.
 $script:prevPolicy=$script:weights
}
$rolloutDir=Join-Path $runRoot 'rollouts'
if(Test-Path $rolloutDir){
 for($r=$resumeRollout+1;$r -le $maxRollouts;$r++){
  if(Test-Path (Join-Path $rolloutDir ("rollout{0:D3}\COMPLETE.mat" -f $r))){ $resumeRollout=$r } else { break }
 }
}
if($resumeRollout -gt 0 -or $resumeBlock -gt 0){
 Write-Output ("RESUME run {0}: block={1} rollout={2}" -f $RunId,$resumeBlock,$resumeRollout)
}

try {
 Start-Worker
 $b0Lock=Join-Path $runRoot 'b0_lock.json'
 if(Test-Path $b0Lock){
  Write-Output 'Stable B0 = locked baseline (skip re-eval; avoids monitor noise rebaseline)...'
  $lock=Get-Content $b0Lock -Raw | ConvertFrom-Json
  $script:b0=@{
   mean=[double]$lock.mean; remote=[double]$lock.remote; ge_bc=[bool]$lock.ge_bc;
   per=@{ '1301'=[double]$lock.tu_1301; '1302'=[double]$lock.tu_1302; '1303'=[double]$lock.tu_1303 }
  }
 } else {
  Write-Output 'Stable B0 = greedy eval of init weights on {1301,1302,1303}...'
  # Lock B0 from the run's init policy (BC or best-ckpt), never from a mid-run resume policy.
  $script:b0=Invoke-GreedyMonitor 0 $script:weights
  @{mean=$script:b0.mean; remote=$script:b0.remote; ge_bc=$script:b0.ge_bc;
    tu_1301=$script:b0.per['1301']; tu_1302=$script:b0.per['1302']; tu_1303=$script:b0.per['1303'];
    init_weights=$script:weights}|
    ConvertTo-Json | Set-Content $b0Lock
 }
 Write-Monitor @{block=0; mean_tu=$script:b0.mean; mean_remote=$script:b0.remote; tu_1301=$script:b0.per['1301']; tu_1302=$script:b0.per['1302']; tu_1303=$script:b0.per['1303']; ge_bc=$script:b0.ge_bc; decision='b0_baseline'}

 for($rollout=1;$rollout -le $maxRollouts;$rollout++){
  if($rollout -le $resumeRollout){ continue }
  Invoke-Rollout $rollout
  if(($rollout%5)-ne 0){ continue }
  $block=[int]($rollout/5)
  $before=$script:prevPolicy
  $pol=Invoke-Update $block
  $cross=Invoke-CrossAgreement $before $pol $block
  $m=Invoke-GreedyMonitor $block $pol
  $gate=Test-BlockGate $script:b0 $m $cross $block
  if(-not $gate.ok){
   # Soft-reject: keep previous policy instead of burning the run on one bad Adam step.
   # Hard-kill only after repeated rejects (no progress path).
   if(-not (Get-Variable -Name rejectStreak -Scope Script -ErrorAction SilentlyContinue)){ $script:rejectStreak=0 }
   $script:rejectStreak++
   Write-Host ("Run {0}: REJECT B{1} ({2}) — revert to previous policy (streak={3})" -f $RunId,$block,($gate.reasons -join '; '),$script:rejectStreak)
   Write-Monitor @{block=$block; mean_tu=$m.mean; mean_remote=$m.remote; tu_1301=$m.per['1301']; tu_1302=$m.per['1302']; tu_1303=$m.per['1303']; ge_bc=$m.ge_bc; cross_agreement=$cross; decision='reject'; reasons=$gate.reasons; reject_streak=$script:rejectStreak}
   $script:weights=$before
   # Quarantine rejected update so resume cannot reload it as the latest block.
   $badUpdate=Join-Path $runRoot ("training\update{0:D2}" -f $block)
   $rejUpdate=Join-Path $runRoot ("training\update{0:D2}_REJECTED" -f $block)
   if(Test-Path $badUpdate){
    try {
     if(Test-Path $rejUpdate){ Remove-Item $rejUpdate -Recurse -Force -ErrorAction SilentlyContinue }
     Move-Item -LiteralPath $badUpdate -Destination $rejUpdate -Force -ErrorAction Stop
    } catch {
     # Fall back: mark rejected in-place so resume skips it.
     Set-Content (Join-Path $badUpdate 'REJECTED.txt') (($gate.reasons -join "`n") + "`n" + $_.Exception.Message)
     Write-Host ("Run {0}: quarantine rename failed for update{1:D2}; marked REJECTED.txt" -f $RunId,$block)
    }
   }
   if($script:rejectStreak -ge 2){
    Set-Content (Join-Path $runRoot 'STABLE_KILL.txt') (("repeated_reject`n") + ($gate.reasons -join "`n"))
    throw ("Stable kill at B{0} after repeated reject: {1}" -f $block,($gate.reasons -join '; '))
   }
   if($block -eq 4 -and -not $ContinueFull){
    Write-Output 'STABLE PROBE PASS at B4 (soft-reject kept prior policy). Re-run with -ContinueFull for 60 + convergence diagnostics.'
    Set-Content (Join-Path $runRoot 'PROBE_PASS.txt') 'stable through B4 with soft-reject of final update'
   }
   continue
  }
  $script:rejectStreak=0
  Write-Monitor @{block=$block; mean_tu=$m.mean; mean_remote=$m.remote; tu_1301=$m.per['1301']; tu_1302=$m.per['1302']; tu_1303=$m.per['1303']; ge_bc=$m.ge_bc; cross_agreement=$cross; decision='continue'; reasons=@()}
  $script:prevPolicy=$pol

  if($block -eq 4 -and -not $ContinueFull){
   Write-Output 'STABLE PROBE PASS at B4. Re-run with -ContinueFull for 60 + convergence diagnostics.'
   Set-Content (Join-Path $runRoot 'PROBE_PASS.txt') 'stable gate held through B4'
  }
 }
 if($ContinueFull -or $maxRollouts -ge 60){
  foreach($vb in @(4,8,12)){
   $need=$false
   foreach($seed in @(1301,1302)){
    if(-not (Test-Path (Join-Path $runRoot ("validation\block{0:D2}\seed{1}\workflow_v2\summary.json" -f $vb,$seed)))){ $need=$true }
   }
   if($need){
    $copied=$true
    foreach($seed in @(1301,1302)){
     $src=Join-Path $runRoot ("floor\block{0:D2}\seed{1}\workflow_v2\summary.json" -f $vb,$seed)
     $dstDir=Join-Path $runRoot ("validation\block{0:D2}\seed{1}\workflow_v2" -f $vb,$seed)
     if(Test-Path $src){
      New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
      Copy-Item $src (Join-Path $dstDir 'summary.json') -Force
     } else { $copied=$false }
    }
    if(-not $copied){
     $tag=('validation_{0:D2}' -f $vb)
     $done=Join-Path $workerRoot ('done_'+$tag+'.json')
     $failed=Join-Path $workerRoot ('failed_'+$tag+'.json')
     Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
     $job=@{kind='validation';block=$vb}|ConvertTo-Json -Compress
     $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
     Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
     while(!(Test-Path $done)){
      if(Test-Path $failed){ throw "validation $vb failed: $(Get-Content $failed -Raw)" }
      if($script:worker.HasExited){ throw "worker exited during validation $vb" }
      Start-Sleep -Milliseconds 200
     }
    }
   }
  }
  & $python (Join-Path $root 'drl\evaluate_dueling_convergence.py') '--run-root' $runRoot '--output' (Join-Path $runRoot 'convergence_diagnostics.json')
  if($LASTEXITCODE -ne 0){ throw 'convergence diagnostics failed' }
 }
} finally {
 New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP')|Out-Null
 if($script:worker){ $script:worker.WaitForExit(15000)|Out-Null; if(-not $script:worker.HasExited){ Stop-Process -Id $script:worker.Id -Force } }
}
Write-Output ("Run {0} finished (max_rollouts={1}). weights={2}" -f $RunId,$maxRollouts,$script:weights)
