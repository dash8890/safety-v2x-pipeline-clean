param(
  [ValidateRange(1,99)][int]$RunId = 27,
  [double]$BcWeight = 0.75,
  [int]$EpochsEarly = 10,
  [int]$EpochsLate = 5,
  [double]$MinAgreement = 0.90,
  [int]$ProbeRollouts = 20,
  [switch]$ContinueFull
)
# Unified learn+improve+converge (NOT Run17 validation-climb remake).
# One gate after each update block:
#   - greedy TU on {1301,1302,1303} vs B0/BC (must not regress)
#   - cross-checkpoint action agreement (must not diverge)
# Rising TU with falling agreement = FAIL (Run17 mode).
# Small optimizer steps + soft BC retention; no hard weight revert.
# light_epsilon: start from valid BC (mean~24 on 1301/1302), not degenerate.
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_corrected_run{0:D2}' -f $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$script:weights=Join-Path $root 'drl\outputs\fresh_candidate_bc.json'
$bcTu=@{ '1301'=19.0; '1302'=29.0; '1303'=13.0 }
$bcMean=(($bcTu['1301']+$bcTu['1302']+$bcTu['1303'])/3.0)
$climbSeeds=@(1301,1302,1303)
$workerRoot=Join-Path $runRoot 'worker'
$script:worker=$null
$totalUpdates=480
$maxRollouts= if($ContinueFull){60}else{$ProbeRollouts}
$rng=[System.Random]::new($RunId * 7919)
$rolloutSeeds=[int[]](83001..83060)
for($i=$rolloutSeeds.Length-1;$i -gt 0;$i--){$j=$rng.Next($i+1);$tmp=$rolloutSeeds[$i];$rolloutSeeds[$i]=$rolloutSeeds[$j];$rolloutSeeds[$j]=$tmp}

if(-not (Test-Path $script:weights)){ throw "BC checkpoint missing: $($script:weights)" }
New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'monitor')|Out-Null
$script:prevPolicy=$script:weights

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
   & $python (Join-Path $root 'drl\build_online80_ledger.py') '--source' (Join-Path $runRoot 'rollouts') '--output' (Join-Path $runRoot 'rollout_ledger.json') *> $null
   if($LASTEXITCODE -ne 0){throw "ledger failed after rollout $rollout"}
   return
  }
 }
 throw "WiLab rollout $rollout failed after $maxRetries attempts"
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
 if(-not (Test-Path $resPath)){ throw "missing monitor results $resPath" }
 $monDir=Join-Path $runRoot ("monitor\block{0:D2}" -f $block)
 New-Item -ItemType Directory -Force -Path $monDir | Out-Null
 Copy-Item $resPath (Join-Path $monDir 'greedy_results.json') -Force
 $res=Get-Content $resPath -Raw | ConvertFrom-Json
 $per=@{}
 foreach($row in $res.results){ $per["$($row.seed)"]=[double]$row.tu }
 $mean=[double]$res.mean_tu
 $remote=[double]$res.mean_remote
 $geBc=($per['1301'] -ge $bcTu['1301']) -and ($per['1302'] -ge $bcTu['1302']) -and ($per['1303'] -ge $bcTu['1303'])
 $aboveBc=($per['1301'] -gt $bcTu['1301']) -and ($per['1302'] -gt $bcTu['1302']) -and ($per['1303'] -gt $bcTu['1303'])
 Write-Host ("Run {0}: greedy B{1} mean={2} (1301={3},1302={4},1303={5}) remote={6} ge_bc={7}" -f $RunId,$block,$mean,$per['1301'],$per['1302'],$per['1303'],$remote,$geBc)
 return ,@{mean=$mean; remote=$remote; per=$per; ge_bc=$geBc; above_bc=$aboveBc}
}
function Read-WithinBlockAgreement([int]$block) {
 $report=Join-Path $runRoot ("training\update{0:D2}\optimizer_updates.json" -f $block)
 $j=Get-Content $report -Raw | ConvertFrom-Json
 $a=[double]$j.history[-1].fixed_state_action_agreement
 Write-Host ("Run {0}: within-block agreement B{1}={2:N3}" -f $RunId,$block,$a)
 return $a
}
function Invoke-CrossAgreement([string]$before,[string]$after,[int]$block) {
 # Only meaningful for dueling↔dueling. Legacy BC is encoder-only under load_state.
 $beforeDoc=Get-Content $before -Raw | ConvertFrom-Json
 if($beforeDoc.architecture -ne 'dueling_ddqn'){
  Write-Host ("Run {0}: skip cross-agreement B{1} (before is not dueling_ddqn)" -f $RunId,$block)
  return $null
 }
 $out=Join-Path $runRoot ("monitor\agreement_b{0:D2}.json" -f $block)
 $log=Join-Path $runRoot ("monitor\agreement_b{0:D2}.log" -f $block)
 & $python (Join-Path $root 'drl\compare_policy_agreement.py') '--before' $before '--after' $after '--output' $out *> $log
 if($LASTEXITCODE -ne 0){ throw "agreement probe failed at block $block : $(Get-Content $log -Raw)" }
 $j=Get-Content $out -Raw | ConvertFrom-Json
 Write-Host ("Run {0}: cross-agreement B{1}={2:N3} changed={3}/{4}" -f $RunId,$block,[double]$j.action_agreement,[int]$j.n_changed,[int]$j.n_states)
 return [double]$j.action_agreement
}
function Invoke-Update([int]$update,[int]$epochs) {
 $updateRoot=Join-Path $runRoot ("training\update{0:D2}" -f $update)
 New-Item -ItemType Directory -Force -Path $updateRoot|Out-Null
 $replay=Join-Path $updateRoot 'replay.npz'
 $policy=Join-Path $updateRoot 'policy.json'
 $report=Join-Path $updateRoot 'optimizer_updates.json'
 $checkpoints=Join-Path $updateRoot 'optimizer_checkpoints'
 Copy-Item -LiteralPath $script:weights -Destination (Join-Path $updateRoot 'input_policy.json') -Force
 $globalUpdateStart = ($update - 1) * $EpochsEarly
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
   '--bc-weight' "$BcWeight" '--cql-alpha' '0.0' *> $trainLog
 if($LASTEXITCODE -ne 0){ throw "DDQN update $update failed" }
 $watch.Stop(); Write-Timing 'optimizer_block' $update $watch.Elapsed.TotalSeconds
 $script:weights=$policy
 Write-Host ("Run {0}: update {1} epochs={2} wrote {3}" -f $RunId,$update,$epochs,$policy)
 return ,$policy
}
function Test-UnifiedGate([hashtable]$b0,[hashtable]$cur,[double]$withinAgr,[Nullable[double]]$crossAgr,[int]$block) {
 # Single outcome: utility hold/climb AND policy coherence. Run17-style
 # validation rise with agreement collapse fails here even if mean looks fine.
 $reasons=@()
 if($cur.remote -lt 1){ $reasons += 'remote_collapsed' }
 if($withinAgr + 1e-12 -lt $MinAgreement){ $reasons += ("within_agreement={0}<{1}" -f $withinAgr,$MinAgreement) }
 if($null -ne $crossAgr -and ($crossAgr + 1e-12 -lt $MinAgreement)){
  $reasons += ("cross_agreement={0}<{1}" -f $crossAgr,$MinAgreement)
 }
 $tol = if($block -le 2){ 1.0 } else { 0.5 }
 if($cur.mean + 1e-9 -lt ($b0.mean - $tol)){
  $reasons += ("mean={0}<b0={1}-tol={2}" -f $cur.mean,$b0.mean,$tol)
 }
 if($block -ge 4 -and -not $cur.ge_bc){
  $reasons += 'below_bc_on_one_or_more_climb_seeds'
 }
 return @{ok=($reasons.Count -eq 0); reasons=$reasons}
}

@{architecture='dueling_ddqn';executor='persistent_matlab_worker';run_id=$RunId;
  campaign='unified_learn_improve_converge';
  init_weights=$script:weights; bc_weight=$BcWeight; cql_alpha=0.0; pbrs=$false;
  explore_profile='light_epsilon'; epsilon=0.05; coverage_rate=0;
  climb_seeds=$climbSeeds; bc_baseline=$bcTu; bc_mean=$bcMean;
  epochs_early=$EpochsEarly; epochs_late=$EpochsLate; min_agreement=$MinAgreement;
  hard_floor=$false;
  unified_gate='every monitored block: agreement>=min AND mean>=B0-tol AND remote>0; B4+: ge_bc on all climb seeds';
  note='Run17 validation climb without agreement is treated as failure, not a template';
  probe_rollouts=$ProbeRollouts; max_rollouts=$maxRollouts}|
  ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runRoot 'run_manifest.json')

$resumeBlock=0; $resumeRollout=0
for($b=12;$b -ge 1;$b--){
 $pol=Join-Path $runRoot ("training\update{0:D2}\policy.json" -f $b)
 if(Test-Path $pol){ $resumeBlock=$b; $script:weights=$pol; break }
}
if($resumeBlock -gt 0){
 $resumeRollout=$resumeBlock*5
 $prev=Join-Path $runRoot ("training\update{0:D2}\policy.json" -f ($resumeBlock-1))
 if(Test-Path $prev){ $script:prevPolicy=$prev }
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

$b0=$null
try {
 Start-Worker
 Write-Output 'Unified B0 = greedy valid BC on {1301,1302,1303}...'
 $b0=Invoke-GreedyMonitor 0 $script:weights
 Write-Monitor @{block=0; mean_tu=$b0.mean; mean_remote=$b0.remote; tu_1301=$b0.per['1301']; tu_1302=$b0.per['1302']; tu_1303=$b0.per['1303']; ge_bc=$b0.ge_bc; agreement=1.0; decision='b0_baseline'}

 for($rollout=1;$rollout -le $maxRollouts;$rollout++){
  if($rollout -le $resumeRollout){ continue }
  Invoke-Rollout $rollout
  if(($rollout%5)-ne 0){ continue }
  $block=[int]($rollout/5)
  $epochs = if($block -ge 9){ $EpochsLate } else { $EpochsEarly }
  $pol=Invoke-Update $block $epochs
  $withinAgr=Read-WithinBlockAgreement $block
  $crossAgr=Invoke-CrossAgreement $script:prevPolicy $pol $block
  # Greedy TU every block on probe. ContinueFull: every 2 blocks + milestones.
  $doGreedy = (-not $ContinueFull) -or (($block % 2) -eq 0) -or ($block -in @(4,8,12))
  if($doGreedy){
   $m=Invoke-GreedyMonitor $block $pol
   $gate=Test-UnifiedGate $b0 $m $withinAgr $crossAgr $block
   Write-Monitor @{block=$block; mean_tu=$m.mean; mean_remote=$m.remote; tu_1301=$m.per['1301']; tu_1302=$m.per['1302']; tu_1303=$m.per['1303']; ge_bc=$m.ge_bc; above_bc=$m.above_bc; within_agreement=$withinAgr; cross_agreement=$crossAgr; decision=($(if($gate.ok){'continue'}else{'kill'})); reasons=$gate.reasons}
   if(-not $gate.ok){
    Set-Content (Join-Path $runRoot 'UNIFIED_KILL.txt') ($gate.reasons -join "`n")
    throw ("Unified kill at B{0}: {1}" -f $block,($gate.reasons -join '; '))
   }
  } else {
   if($withinAgr + 1e-12 -lt $MinAgreement -or ($null -ne $crossAgr -and $crossAgr + 1e-12 -lt $MinAgreement)){
    $msg=("within={0} cross={1} min={2}" -f $withinAgr,$crossAgr,$MinAgreement)
    Set-Content (Join-Path $runRoot 'UNIFIED_KILL.txt') $msg
    throw ("Unified kill at B{0}: agreement collapse ({1})" -f $block,$msg)
   }
   Write-Monitor @{block=$block; within_agreement=$withinAgr; cross_agreement=$crossAgr; decision='agreement_only_continue'}
  }
  $script:prevPolicy=$pol

  if($block -eq 4 -and -not $ContinueFull){
   # Probe pass requires ge_bc already (gate) and agreement held — then extend.
   Write-Output 'UNIFIED PROBE PASS at B4. Re-run with -ContinueFull for 60 + convergence diagnostics.'
   Set-Content (Join-Path $runRoot 'PROBE_PASS.txt') 'unified gate held through B4'
  }
 }
 if($ContinueFull -or $maxRollouts -ge 60){
  # Milestone validation for evaluate_dueling_convergence (1301/1302) at 4,8,12 if missing
  foreach($vb in @(4,8,12)){
   $need=$false
   foreach($seed in @(1301,1302)){
    if(-not (Test-Path (Join-Path $runRoot ("validation\block{0:D2}\seed{1}\workflow_v2\summary.json" -f $vb,$seed)))){ $need=$true }
   }
   if($need){
    # Reuse floor results when seeds overlap: copy 1301/1302 summaries if present under floor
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
     Write-Output ("Run {0}: running validation block {1} for convergence diagnostics" -f $RunId,$vb)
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
  # Final unified scorecard: diagnostics converged AND last greedy ge_bc / above_bc when available
  $conv=Get-Content (Join-Path $runRoot 'convergence_diagnostics.json') -Raw | ConvertFrom-Json
  $lastMon=Get-Content (Join-Path $runRoot 'unified_monitor.jsonl') | Select-Object -Last 1 | ConvertFrom-Json
  $score=@{
    converged_diagnostics=[bool]$conv.converged
    final_agreement_diag=$conv.stage3_stable_convergence.final_action_agreement
    last_monitor_ge_bc=$lastMon.ge_bc
    last_monitor_mean=$lastMon.mean_tu
    bc_mean=$bcMean
    unified_success=([bool]$conv.converged -and [bool]$lastMon.ge_bc -and [double]$lastMon.mean_tu -ge $bcMean)
  }
  $score | ConvertTo-Json | Set-Content (Join-Path $runRoot 'unified_scorecard.json')
  Write-Output ("UNIFIED SCORECARD: {0}" -f (($score | ConvertTo-Json -Compress)))
 }
} finally {
 New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP')|Out-Null
 if($script:worker){ $script:worker.WaitForExit(15000)|Out-Null; if(-not $script:worker.HasExited){ Stop-Process -Id $script:worker.Id -Force } }
}
Write-Output ("Run {0} finished (max_rollouts={1}). weights={2}" -f $RunId,$maxRollouts,$script:weights)
