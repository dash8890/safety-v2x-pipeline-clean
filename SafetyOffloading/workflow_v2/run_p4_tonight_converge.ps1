param(
  [ValidateRange(1,99)][int]$RunId = 42,
  [int]$MaxPairs = 12,
  [int]$PlateauBlocks = 2,
  [double]$LearningRate = 1e-5,
  [string]$InitWeights = '',
  [int]$PairWinDup = 5,
  [double]$PairKeepLossFrac = 0.2,
  [int]$TdSteps = 1024,
  [double]$WinCeWeight = 2.0,
  [double]$TdWeight = 0.25,
  [switch]$ClimbSeedPairs,
  [int[]]$FocusPairSeeds = @(),
  [double]$Floor1301 = 19,
  [double]$Floor1302 = 29,
  [double]$Floor1303 = 13,
  [double]$InitChampSum = 61
)
# Tonight convergence campaign:
# - matched 16-D init (NO 22-D expand / NO CE warmup)
# - climb-suite CPI: >= BC on 1301/1302/1303 AND sum > champ sum
# - paired greedy + single-dev; optional climb-seed paired explore
# - win-weighted replay + larger TD proposals
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_tonight_run{0:D2}' -f $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$legacyBc=Join-Path $root 'drl\outputs\fresh_candidate_bc.json'
$matched=Join-Path $root 'drl\outputs\fresh_candidate_bc_dueling_matched_traj.json'
$climbSeeds=@(1301,1302,1303)
$bcFloor=@{ '1301'=[double]$Floor1301; '1302'=[double]$Floor1302; '1303'=[double]$Floor1303 }
$workerRoot=Join-Path $runRoot 'worker'
$script:worker=$null
$rng=[System.Random]::new($RunId * 7919)
$pairSource = if($FocusPairSeeds -and $FocusPairSeeds.Count -gt 0){ [int[]]$FocusPairSeeds } else { [int[]]$climbSeeds }
if($ClimbSeedPairs -or ($FocusPairSeeds -and $FocusPairSeeds.Count -gt 0)){
  # Experience on focused seeds (default: full climb suite).
  $pairSeeds=@()
  while($pairSeeds.Count -lt $MaxPairs){
    foreach($s in $pairSource){ $pairSeeds += [int]$s }
  }
  $pairSeeds=[int[]]($pairSeeds[0..($MaxPairs-1)])
} else {
  $pairSeeds=[int[]](84001..84060)
  for($i=$pairSeeds.Length-1;$i -gt 0;$i--){$j=$rng.Next($i+1);$tmp=$pairSeeds[$i];$pairSeeds[$i]=$pairSeeds[$j];$pairSeeds[$j]=$tmp}
}

if(-not $InitWeights){ $InitWeights=$matched }
if(-not (Test-Path $InitWeights)){ throw "missing init: $InitWeights" }
$initDoc=Get-Content $InitWeights -Raw | ConvertFrom-Json
if([int]$initDoc.input_dim -ne 16){ throw "tonight run requires 16-D init, got $($initDoc.input_dim)" }

New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'monitor'),(Join-Path $runRoot 'training')|Out-Null
Copy-Item -LiteralPath $InitWeights -Destination (Join-Path $runRoot 'champion0.json') -Force
$script:weights=(Join-Path $runRoot 'champion0.json')
$script:champion=$script:weights
$script:champPer=@{}
$script:champSum=[double]$InitChampSum
$script:acceptedOnce=$false
$script:acceptCount=0
$script:noImproveStreak=0
$script:exploreProfile='single_dev'
$script:tdSteps=[Math]::Max(16,$TdSteps)

function Write-Timing([string]$kind,[int]$id,[double]$seconds) {
 [pscustomobject]@{utc=(Get-Date).ToUniversalTime().ToString('o');kind=$kind;id=$id;seconds=$seconds}|ConvertTo-Json -Compress|Add-Content (Join-Path $runRoot 'timings.jsonl')
}
function Write-Monitor($obj) {
 $obj | ConvertTo-Json -Compress -Depth 8 | Add-Content (Join-Path $runRoot 'unified_monitor.jsonl')
}
function Start-Worker {
 New-Item -ItemType Directory -Force -Path $workerRoot|Out-Null
 $pidFile=Join-Path $workerRoot 'worker.pid'
 if(Test-Path $pidFile){
  $oldPid=[int](Get-Content $pidFile -Raw)
  Stop-Process -Id $oldPid -Force -ErrorAction SilentlyContinue
  Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
 }
 Remove-Item -LiteralPath (Join-Path $workerRoot 'READY'),(Join-Path $workerRoot 'STOP'),(Join-Path $workerRoot 'job.json') -Force -ErrorAction SilentlyContinue
 Get-ChildItem $workerRoot -Filter 'failed_*.json' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
 $wrapper=Join-Path $root 'run_p4_matlab_worker.ps1'
 $script:worker=Start-Process -FilePath 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',$wrapper,'-RunName',$runName,'-WorkerRoot',$workerRoot) -WindowStyle Hidden -RedirectStandardOutput (Join-Path $workerRoot 'matlab.log') -RedirectStandardError (Join-Path $workerRoot 'matlab.error.log') -PassThru
 $script:worker.Id | Set-Content $pidFile
 $deadline=(Get-Date).AddMinutes(3)
 while(!(Test-Path (Join-Path $workerRoot 'READY'))){ if((Get-Date)-gt $deadline){ throw 'MATLAB worker not ready' }; Start-Sleep -Milliseconds 250 }
}
function Invoke-Floor([int]$block,[string]$policyPath,[int[]]$seeds) {
 $tag=('floor_{0:D2}' -f $block)
 $done=Join-Path $workerRoot ("done_$tag.json")
 $failed=Join-Path $workerRoot ("failed_$tag.json")
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $job=@{kind='floor_validation';block=$block;weights_json=$policyPath.Replace('\','/');seeds=$seeds;fresh_allow_reject_triage=$false}|ConvertTo-Json -Compress
 $tmp=Join-Path $workerRoot 'job.tmp'; Set-Content -LiteralPath $tmp -Value $job -NoNewline
 Move-Item -LiteralPath $tmp -Destination (Join-Path $workerRoot 'job.json') -Force
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 while(!(Test-Path $done)){
  if(Test-Path $failed){ throw "floor block $block failed: $(Get-Content $failed -Raw)" }
  if($script:worker.HasExited){ throw "worker exited during floor $block" }
  Start-Sleep -Milliseconds 200
 }
 $watch.Stop(); Write-Timing 'floor_validation' $block $watch.Elapsed.TotalSeconds
 $resPath=Join-Path $runRoot ("floor\block{0:D2}\floor_results.json" -f $block)
 $res=Get-Content $resPath -Raw | ConvertFrom-Json
 $per=@{}
 foreach($row in $res.results){ $per["$($row.seed)"]=[double]$row.tu }
 $sum=0.0; foreach($s in $seeds){ $sum += [double]$per["$s"] }
 return ,@{mean=[double]$res.mean_tu; remote=[double]$res.mean_remote; per=$per; sum=$sum}
}
function Invoke-Rollout([int]$rollout,[string]$profile,[int]$pairSeed) {
 $done=Join-Path $workerRoot ('done_{0:D3}.json' -f $rollout)
 $failed=Join-Path $workerRoot ('failed_{0:D3}.json' -f $rollout)
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $seedBase=$pairSeed-$rollout
 $job=@{
   rollout_id=$rollout
   weights_json=$script:weights.Replace('\','/')
   seed_base=$seedBase
   explore_profile=$profile
 } | ConvertTo-Json -Compress
 $tmp=Join-Path $workerRoot 'job.tmp'; Set-Content -LiteralPath $tmp -Value $job -NoNewline
 Move-Item -LiteralPath $tmp -Destination (Join-Path $workerRoot 'job.json') -Force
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
function Invoke-TdUpdate([int]$block,[int]$steps) {
 $updateRoot=Join-Path $runRoot ("training\update{0:D2}" -f $block)
 New-Item -ItemType Directory -Force -Path $updateRoot|Out-Null
 $replay=Join-Path $updateRoot 'replay.npz'
 $policy=Join-Path $updateRoot 'policy.json'
 $report=Join-Path $updateRoot 'optimizer_updates.json'
 Copy-Item -LiteralPath $script:weights -Destination (Join-Path $updateRoot 'input_policy.json') -Force
 & $python (Join-Path $root 'drl\build_fresh_p4_replay.py') `
   '--source' (Join-Path $runRoot 'rollouts') '--output' $replay `
   '--tu-aligned' '--gamma' '1.0' '--n-step' '3' `
   '--pair-win-dup' "$PairWinDup" '--pair-keep-loss-frac' "$PairKeepLossFrac" `
   '--seed' (200000*$RunId+$block) *> (Join-Path $updateRoot 'replay_build.log')
 if($LASTEXITCODE -ne 0){ throw "replay build failed at update $block" }
 & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
   '--seed' (200000*$RunId+$block) '--replay' $replay '--init' $script:weights `
   '--output' $policy '--report' $report '--checkpoint-dir' (Join-Path $updateRoot 'optimizer_checkpoints') `
   '--checkpoint-every' 999 '--epochs' 1 `
   '--global-update-start' (($block-1)*$steps) '--total-updates' 2000 `
   '--bc-weight' '0' '--anchor-weight' '0' '--td-weight' "$TdWeight" `
   '--lr' "$LearningRate" '--cql-alpha' '0.0' `
   '--strict-init' '--max-optimizer-steps' "$steps" '--minibatch-size' '64' `
   '--gamma' '1.0' '--n-step' '3' '--win-ce-weight' "$WinCeWeight" `
   *> (Join-Path $updateRoot 'train.log')
 if($LASTEXITCODE -ne 0){ throw "DDQN update $block failed" }
 return ,$policy
}
function Test-ClimbAccept([hashtable]$champ,[hashtable]$cand) {
 $reasons=@()
 foreach($s in $climbSeeds){
  $key="$s"
  if(-not $cand.per.ContainsKey($key)){ $reasons += "missing_seed_$s"; continue }
  if($cand.per[$key] + 1e-12 -lt $bcFloor[$key]){
   $reasons += ("seed{0}={1}<bc={2}" -f $s,$cand.per[$key],$bcFloor[$key])
  }
 }
 # Strict improvement only (ties must reject). Do NOT use cand+eps <= champ —
  # that incorrectly accepts equal sums.
  if($cand.sum -le ($champ.sum + 1e-12)){
  $reasons += ("sum={0}<=champ={1}" -f $cand.sum,$champ.sum)
 }
 return @{ok=($reasons.Count -eq 0); reasons=$reasons}
}
function Update-ExploreStage {
 if($script:acceptCount -ge 3){
  $script:exploreProfile='light_eps_climb'
  $script:tdSteps=[Math]::Max($TdSteps, 512)
 } elseif($script:acceptCount -ge 1){
  $script:exploreProfile='multi_dev'
  $script:tdSteps=[Math]::Max($TdSteps, 384)
 } else {
  # Stay on controlled deviations until first real climb accept; keep large TD budget.
  $script:exploreProfile= if($ClimbSeedPairs){ 'multi_dev' } else { 'single_dev' }
  $script:tdSteps=[Math]::Max(16,$TdSteps)
 }
}

@{architecture='dueling_ddqn';campaign='tonight_matched_climb_cpi';run_id=$RunId;
  input_dim=16; init=$InitWeights; climb_seeds=$climbSeeds; bc_floor=$bcFloor;
  max_pairs=$MaxPairs; lr=$LearningRate; tu_aligned=$true; gamma=1.0;
  pair_win_dup=$PairWinDup; pair_keep_loss_frac=$PairKeepLossFrac;
  td_steps=$TdSteps; climb_seed_pairs=[bool]$ClimbSeedPairs; pair_seeds=$pairSeeds;
  success='accepted TD updates with climb >= BC and sum>champ; progressive explore'}|
  ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runRoot 'run_manifest.json')

try {
 Start-Worker
 Write-Output 'TONIGHT: Stage0 climb floor on matched init (must be 19/29/13)...'
 $champ0=Invoke-Floor 0 $script:champion $climbSeeds
 $script:champPer=$champ0.per
 $script:champSum=$champ0.sum
 Write-Host ("TONIGHT champ0 sum={0} per={1}" -f $champ0.sum,(($climbSeeds | ForEach-Object { "$_=$($champ0.per["$_"])" }) -join ','))
 Write-Monitor @{block=0; kind='champ0'; mean_tu=$champ0.mean; sum=$champ0.sum; per=$champ0.per}
 foreach($s in $climbSeeds){
  if([double]$champ0.per["$s"] + 1e-12 -lt [double]$bcFloor["$s"]){
   throw ("Stage0 FAIL: seed {0} TU={1} < floor {2}. Do not train." -f $s,$champ0.per["$s"],$bcFloor["$s"])
  }
 }
 $script:champPer=$champ0.per
 $script:champSum=$champ0.sum
 Set-Content (Join-Path $runRoot 'STAGE0_PASS.txt') ("floor={0}/{1}/{2} sum={3}" -f $champ0.per['1301'],$champ0.per['1302'],$champ0.per['1303'],$champ0.sum)
 Write-Output 'TONIGHT: Stage0 PASS. Starting paired climb CPI overnight...'

 $floorBlock=1
 $rollout=1
 for($pair=1; $pair -le $MaxPairs; $pair++){
  Update-ExploreStage
  $pairSeed=$pairSeeds[$pair-1]
  Write-Output ("TONIGHT pair {0}/{1} seed={2} explore={3} td_steps={4}" -f $pair,$MaxPairs,$pairSeed,$script:exploreProfile,$script:tdSteps)
  Invoke-Rollout $rollout 'greedy' $pairSeed
  $rollout++
  Invoke-Rollout $rollout $script:exploreProfile $pairSeed
  $rollout++

  if(($pair % 5) -ne 0){ continue }

  $block=[int]($pair/5)
  $candPolicy=Invoke-TdUpdate $block $script:tdSteps
  $cand=Invoke-Floor $floorBlock $candPolicy $climbSeeds
  $floorBlock++
  $gate=Test-ClimbAccept @{sum=$script:champSum; per=$script:champPer} $cand
  Write-Monitor @{block=$block; kind='candidate'; mean_tu=$cand.mean; sum=$cand.sum; per=$cand.per; gate=$gate; explore=$script:exploreProfile; td_steps=$script:tdSteps}
  if($gate.ok){
   $script:weights=$candPolicy
   $script:champion=$candPolicy
   $script:champPer=$cand.per
   $script:champSum=$cand.sum
   $script:acceptedOnce=$true
   $script:acceptCount++
   $script:noImproveStreak=0
   Write-Host ("TONIGHT ACCEPT B{0} sum {1} per={2} accepts={3}" -f $block,$cand.sum,(($climbSeeds | ForEach-Object { "$_=$($cand.per["$_"])" }) -join ','),$script:acceptCount)
   Set-Content (Join-Path $runRoot ('ACCEPT_B{0:D2}.txt' -f $block)) ("sum={0}" -f $cand.sum)
  } else {
   $script:noImproveStreak++
   Write-Host ("TONIGHT REJECT B{0}: {1}" -f $block,($gate.reasons -join '; '))
   if($script:noImproveStreak -ge $PlateauBlocks){
    Write-Output ("TONIGHT plateau after {0} non-improving blocks — stop." -f $PlateauBlocks)
    break
   }
   # Retry at 2x TD steps (capped).
   $retrySteps=[Math]::Min(1024, 2*$script:tdSteps)
   if($retrySteps -gt $script:tdSteps){
    $candPolicy2=Invoke-TdUpdate ($block+50) $retrySteps
    $cand2=Invoke-Floor $floorBlock $candPolicy2 $climbSeeds
    $floorBlock++
    $gate2=Test-ClimbAccept @{sum=$script:champSum; per=$script:champPer} $cand2
    Write-Monitor @{block=$block; kind='candidate_retry'; mean_tu=$cand2.mean; sum=$cand2.sum; per=$cand2.per; gate=$gate2; td_steps=$retrySteps}
    if($gate2.ok){
     $script:weights=$candPolicy2
     $script:champion=$candPolicy2
     $script:champPer=$cand2.per
     $script:champSum=$cand2.sum
     $script:acceptedOnce=$true
     $script:acceptCount++
     $script:noImproveStreak=0
     Write-Host ("TONIGHT ACCEPT-RETRY B{0} sum {1} steps={2}" -f $block,$cand2.sum,$retrySteps)
    }
   }
  }
 }

 $final=Invoke-Floor $floorBlock $script:champion $climbSeeds
 $wins=0; $losses=0
 foreach($s in $climbSeeds){
  if($final.per["$s"] -gt $bcFloor["$s"] + 1e-12){ $wins++ }
  elseif($final.per["$s"] + 1e-12 -lt $bcFloor["$s"]){ $losses++ }
 }
 $strictImprove=($final.sum -gt ([double]$InitChampSum + 1e-12))
 $report=@{
  success=($script:acceptedOnce -and $losses -eq 0 -and $strictImprove)
  accepted_once=$script:acceptedOnce
  accept_count=$script:acceptCount
  champion_policy=$script:champion
  champion_sum=$final.sum
  champion_per=$final.per
  bc_floor=$bcFloor
  init_champ_sum=$InitChampSum
  focus_pair_seeds=$pairSource
  wins_vs_floor=$wins
  losses_vs_floor=$losses
  strict_improve_over_init=$strictImprove
  note='success requires accepted TD update with no floor regression and sum>init champ'
 }
 $report | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runRoot 'TONIGHT_RESULT.json')
 if($report.success){
  Set-Content (Join-Path $runRoot 'TONIGHT_SUCCESS.txt') ('accepts={0} sum={1}' -f $script:acceptCount,$final.sum)
  Write-Output ("TONIGHT SUCCESS accepts={0} sum={1}" -f $script:acceptCount,$final.sum)
 } else {
  Set-Content (Join-Path $runRoot 'TONIGHT_FAIL.txt') (('accepted={0} accepts={1} losses={2} sum={3} improve={4}' -f $script:acceptedOnce,$script:acceptCount,$losses,$final.sum,$strictImprove))
  Write-Output ("TONIGHT FAIL: accepted={0} accepts={1} losses={2} sum={3} improve={4}" -f $script:acceptedOnce,$script:acceptCount,$losses,$final.sum,$strictImprove)
 }
}
finally {
 if($script:worker -and -not $script:worker.HasExited){
  New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP') | Out-Null
  $script:worker.WaitForExit(20000) | Out-Null
 }
}
Write-Output ("TONIGHT run {0} finished. champion={1}" -f $RunId,$script:champion)
