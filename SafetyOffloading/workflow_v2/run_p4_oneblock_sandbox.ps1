param(
  [ValidateRange(1,99)][int]$RunId = 28,
  [int]$Rollouts = 5,
  [int]$Epochs = 5,
  [double]$BcWeight = 1.0,
  [double]$AnchorWeight = 0.0,
  [double]$TdWeight = 1.0,
  [double]$LearningRate = 1e-4,
  [double]$MinWithinAgreement = 0.90
)
# One-block sandbox from the true dueling BC warm start.
# Purpose: answer only one question before any longer run:
# does the first online update preserve competence?
# Note: BC warm starts are classifiers; full-weight TD is known to explode Q-scale.
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_corrected_run{0:D2}' -f $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$script:weights=Join-Path $root 'drl\outputs\fresh_candidate_bc_dueling.json'
$bcTu=@{ '1301'=19.0; '1302'=29.0; '1303'=13.0 }
$climbSeeds=@(1301,1302,1303)
$workerRoot=Join-Path $runRoot 'worker'
$script:worker=$null
$rng=[System.Random]::new($RunId * 7919)
$rolloutSeeds=[int[]](83001..83060)
for($i=$rolloutSeeds.Length-1;$i -gt 0;$i--){$j=$rng.Next($i+1);$tmp=$rolloutSeeds[$i];$rolloutSeeds[$i]=$rolloutSeeds[$j];$rolloutSeeds[$j]=$tmp}

if(-not (Test-Path $script:weights)){ throw "missing dueling BC init: $script:weights" }
New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'monitor') | Out-Null

function Write-Timing([string]$kind,[int]$id,[double]$seconds) {
 [pscustomobject]@{utc=(Get-Date).ToUniversalTime().ToString('o');kind=$kind;id=$id;seconds=$seconds}|ConvertTo-Json -Compress|Add-Content (Join-Path $runRoot 'timings.jsonl')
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
   explore_profile='light_epsilon'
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
 $res=Get-Content $resPath -Raw | ConvertFrom-Json
 $per=@{}
 foreach($row in $res.results){ $per["$($row.seed)"]=[double]$row.tu }
 $mean=[double]$res.mean_tu
 $remote=[double]$res.mean_remote
 $geBc=($per['1301'] -ge $bcTu['1301']) -and ($per['1302'] -ge $bcTu['1302']) -and ($per['1303'] -ge $bcTu['1303'])
 Write-Host ("Sandbox B{0}: mean={1} (1301={2},1302={3},1303={4}) remote={5} ge_bc={6}" -f $block,$mean,$per['1301'],$per['1302'],$per['1303'],$remote,$geBc)
 return ,@{mean=$mean; remote=$remote; per=$per; ge_bc=$geBc}
}
function Invoke-Update([int]$block) {
 $updateRoot=Join-Path $runRoot ("training\update{0:D2}" -f $block)
 New-Item -ItemType Directory -Force -Path $updateRoot|Out-Null
 $replay=Join-Path $updateRoot 'replay.npz'
 $policy=Join-Path $updateRoot 'policy.json'
 $report=Join-Path $updateRoot 'optimizer_updates.json'
 $checkpoints=Join-Path $updateRoot 'optimizer_checkpoints'
 Copy-Item -LiteralPath $script:weights -Destination (Join-Path $updateRoot 'input_policy.json') -Force
 & $python (Join-Path $root 'drl\build_fresh_p4_replay.py') '--source' (Join-Path $runRoot 'rollouts') '--output' $replay *> (Join-Path $updateRoot 'replay_build.log')
 if($LASTEXITCODE -ne 0){ throw "replay build failed" }
 & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
   '--seed' (100000*$RunId+$block) '--replay' $replay '--init' $script:weights `
   '--output' $policy '--report' $report '--checkpoint-dir' $checkpoints `
   '--checkpoint-every' $Epochs '--epochs' $Epochs `
   '--global-update-start' '0' '--total-updates' '480' `
   '--bc-weight' "$BcWeight" '--anchor-policy' $script:weights '--anchor-weight' "$AnchorWeight" `
   '--td-weight' "$TdWeight" '--lr' "$LearningRate" '--cql-alpha' '0.0' *> (Join-Path $updateRoot 'train.log')
 if($LASTEXITCODE -ne 0){ throw "DDQN update failed" }
 $script:weights=$policy
 Write-Host ("Sandbox update wrote {0}" -f $policy)
 return ,$policy
}
function Read-WithinAgreement([int]$block) {
 $report=Get-Content (Join-Path $runRoot ("training\update{0:D2}\optimizer_updates.json" -f $block)) -Raw | ConvertFrom-Json
 return [double]$report.history[-1].fixed_state_action_agreement
}
function Read-CrossAgreement([string]$before,[string]$after) {
 $out=Join-Path $runRoot 'monitor\cross_agreement_b01.json'
 & $python (Join-Path $root 'drl\compare_policy_agreement.py') '--before' $before '--after' $after '--output' $out *> (Join-Path $runRoot 'monitor\cross_agreement_b01.log')
 if($LASTEXITCODE -ne 0){ throw "cross agreement failed" }
 $j=Get-Content $out -Raw | ConvertFrom-Json
 return [double]$j.action_agreement
}

try {
 Start-Worker
 $b0=Invoke-GreedyMonitor 0 $script:weights
 for($r=1;$r -le $Rollouts;$r++){ Invoke-Rollout $r }
 $before=$script:weights
 $after=Invoke-Update 1
 $b1=Invoke-GreedyMonitor 1 $after
 $within=Read-WithinAgreement 1
 $cross=Read-CrossAgreement $before $after
 $summary=@{
   init_weights=$before
   updated_weights=$after
   rollouts=$Rollouts
   epochs=$Epochs
   bc_weight=$BcWeight
   anchor_weight=$AnchorWeight
   td_weight=$TdWeight
   lr=$LearningRate
   b0=$b0
   b1=$b1
   within_agreement=$within
   cross_agreement=$cross
   preserves_remote=([double]$b1.remote -gt 0)
   preserves_mean=([double]$b1.mean -ge [double]$b0.mean - 1.0)
   preserves_bc=([bool]$b1.ge_bc)
   acceptable=([double]$cross -ge 0.90 -and [double]$b1.remote -gt 0 -and [double]$b1.mean -ge [double]$b0.mean - 1.0)
 }
 $summary | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runRoot 'sandbox_result.json')
 Write-Output ("SANDBOX RESULT: {0}" -f (($summary | ConvertTo-Json -Compress)))
} finally {
 New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP') | Out-Null
 if($script:worker){ $script:worker.WaitForExit(15000)|Out-Null; if(-not $script:worker.HasExited){ Stop-Process -Id $script:worker.Id -Force } }
}
