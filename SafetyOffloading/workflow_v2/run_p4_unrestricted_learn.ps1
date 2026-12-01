param(
  [ValidateRange(1,99)][int]$RunId = 48,
  [ValidateSet('BcInit','Random')]$Mode = 'BcInit',
  [int]$MaxPairs = 20,
  [int]$UpdateEvery = 5,
  [int]$TdSteps = 1024,
  [double]$LearningRate = 1e-5,
  [double]$WinCeWeight = 0.0,
  [double]$TdWeight = 1.0,
  [int]$PairWinDup = 0,
  [double]$PairKeepLossFrac = 0.2,
  [string]$InitWeights = '',
  [string]$ExploreProfile = 'single_dev',
  [int[]]$HoldSeeds = @(),
  [double]$Floor1301 = 21,
  [double]$Floor1302 = 29,
  [double]$Floor1303 = 18,
  [double]$BcChampSum = 68
)
# Unrestricted online DDQN: always adopt TD updates.
# BC floors/sum are FINAL EVAL ONLY — not a per-update CPI gate.
# Tracks best-by-climb-sum checkpoint separately from the live weights.
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_unrestricted_{0}_run{1:D2}' -f $Mode.ToLower(), $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$matched=Join-Path $root 'drl\outputs\fresh_candidate_bc_dueling_matched_traj.json'
$climbSeeds=@(1301,1302,1303)
$bcFloor=@{ '1301'=[double]$Floor1301; '1302'=[double]$Floor1302; '1303'=[double]$Floor1303 }
$workerRoot=Join-Path $runRoot 'worker'
$script:worker=$null
$rng=[System.Random]::new($RunId * 7919)
$pairSeeds=[int[]]@()
$cycle=@(1301,1302,1303)
while($pairSeeds.Count -lt $MaxPairs){
  foreach($s in $cycle){ $pairSeeds += [int]$s; if($pairSeeds.Count -ge $MaxPairs){ break } }
}

if(-not $InitWeights){
  if($Mode -eq 'BcInit'){
    $InitWeights=$matched
  } else {
    $InitWeights=Join-Path $runRoot 'random_init.json'
  }
}
New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'monitor'),(Join-Path $runRoot 'training')|Out-Null
if($Mode -eq 'Random' -and -not (Test-Path $InitWeights)){
  & $python (Join-Path $root 'drl\init_random_dueling.py') '--output' $InitWeights '--input-dim' '16' '--seed' (900000+$RunId)
  if($LASTEXITCODE -ne 0){ throw 'random init failed' }
}
if(-not (Test-Path $InitWeights)){ throw "missing init: $InitWeights" }
$initDoc=Get-Content $InitWeights -Raw | ConvertFrom-Json
if([int]$initDoc.input_dim -ne 16){ throw "unrestricted run requires 16-D init, got $($initDoc.input_dim)" }

Copy-Item -LiteralPath $InitWeights -Destination (Join-Path $runRoot 'live0.json') -Force
$script:weights=(Join-Path $runRoot 'live0.json')
$script:bestPolicy=$script:weights
$script:bestSum=-1.0
$script:bestPer=@{}
$script:liveSum=-1.0
$script:curve=@()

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
   '--tu-aligned' '--gamma' '0.99' '--n-step' '3' `
   '--pair-win-dup' "$PairWinDup" '--pair-keep-loss-frac' "$PairKeepLossFrac" `
   '--seed' (300000*$RunId+$block) *> (Join-Path $updateRoot 'replay_build.log')
 if($LASTEXITCODE -ne 0){ throw "replay build failed at update $block" }
 & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
   '--seed' (300000*$RunId+$block) '--replay' $replay '--init' $script:weights `
   '--output' $policy '--report' $report '--checkpoint-dir' (Join-Path $updateRoot 'optimizer_checkpoints') `
   '--checkpoint-every' 999 '--epochs' 1 `
   '--global-update-start' (($block-1)*$steps) '--total-updates' 2000 `
   '--bc-weight' '0' '--anchor-weight' '0' '--td-weight' "$TdWeight" `
   '--lr' "$LearningRate" '--cql-alpha' '0.0' `
   '--strict-init' '--max-optimizer-steps' "$steps" '--minibatch-size' '64' `
   '--gamma' '0.99' '--n-step' '3' '--win-ce-weight' "$WinCeWeight" `
   *> (Join-Path $updateRoot 'train.log')
 if($LASTEXITCODE -ne 0){ throw "DDQN update $block failed" }
 return ,$policy
}
function Update-Best([hashtable]$mon,[string]$policyPath,[int]$block) {
 $script:liveSum=$mon.sum
 if($mon.sum -gt ($script:bestSum + 1e-12)){
  $script:bestSum=$mon.sum
  $script:bestPer=$mon.per
  $script:bestPolicy=$policyPath
  Copy-Item -LiteralPath $policyPath -Destination (Join-Path $runRoot 'best_policy.json') -Force
  Write-Host ("UNRESTRICTED NEW_BEST B{0} sum={1} per={2}" -f $block,$mon.sum,(($climbSeeds | ForEach-Object { "$_=$($mon.per["$_"])" }) -join ','))
 }
}

@{architecture='dueling_ddqn';campaign='unrestricted_learn';mode=$Mode;run_id=$RunId;
  input_dim=16; init=$InitWeights; climb_seeds=$climbSeeds; bc_floor=$bcFloor; bc_champ_sum=$BcChampSum;
  max_pairs=$MaxPairs; update_every=$UpdateEvery; lr=$LearningRate; explore=$ExploreProfile;
  success='best climb sum > BC champ sum with no per-seed floor losses; learning curve must move';
  note='BC is final-eval only; every TD update is adopted'}|
  ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runRoot 'run_manifest.json')

try {
 Start-Worker
 Write-Output ("UNRESTRICTED: mode={0} init={1}" -f $Mode,$InitWeights)
 $floorBlock=0
 $base=Invoke-Floor $floorBlock $script:weights $climbSeeds
 $floorBlock++
 Update-Best $base $script:weights 0
 Write-Host ("UNRESTRICTED base sum={0} per={1}" -f $base.sum,(($climbSeeds | ForEach-Object { "$_=$($base.per["$_"])" }) -join ','))
 Write-Monitor @{block=0; kind='base'; mean_tu=$base.mean; sum=$base.sum; per=$base.per; mode=$Mode}
 $script:curve += @{block=0; sum=$base.sum; per=$base.per; adopted=$true}

 $rollout=1
 $updateBlock=0
 for($pair=1; $pair -le $MaxPairs; $pair++){
  $pairSeed=$pairSeeds[$pair-1]
  $pairExplore=$ExploreProfile
  if($HoldSeeds -and ($HoldSeeds -contains [int]$pairSeed)){
    # Do not single_dev-perturb hold seeds (e.g. 1302): greedy+greedy only.
    $pairExplore='greedy'
  }
  Write-Output ("UNRESTRICTED pair {0}/{1} seed={2} explore={3}" -f $pair,$MaxPairs,$pairSeed,$pairExplore)
  Invoke-Rollout $rollout 'greedy' $pairSeed
  $rollout++
  Invoke-Rollout $rollout $pairExplore $pairSeed
  $rollout++

  if(($pair % $UpdateEvery) -ne 0){ continue }

  $updateBlock++
  $candPolicy=Invoke-TdUpdate $updateBlock $TdSteps
  # Always adopt — no CPI.
  $script:weights=$candPolicy
  Copy-Item -LiteralPath $candPolicy -Destination (Join-Path $runRoot 'live.json') -Force
  $cand=Invoke-Floor $floorBlock $candPolicy $climbSeeds
  $floorBlock++
  Update-Best $cand $candPolicy $updateBlock
  Write-Host ("UNRESTRICTED ADOPT B{0} sum={1} best={2} per={3}" -f $updateBlock,$cand.sum,$script:bestSum,(($climbSeeds | ForEach-Object { "$_=$($cand.per["$_"])" }) -join ','))
  Write-Monitor @{block=$updateBlock; kind='adopt'; mean_tu=$cand.mean; sum=$cand.sum; best_sum=$script:bestSum; per=$cand.per; mode=$Mode}
  $script:curve += @{block=$updateBlock; sum=$cand.sum; per=$cand.per; adopted=$true}
 }

 $finalBest=Invoke-Floor $floorBlock $script:bestPolicy $climbSeeds
 $floorBlock++
 $wins=0; $losses=0
 foreach($s in $climbSeeds){
  if($finalBest.per["$s"] -gt $bcFloor["$s"] + 1e-12){ $wins++ }
  elseif($finalBest.per["$s"] + 1e-12 -lt $bcFloor["$s"]){ $losses++ }
 }
 $beatBc=($finalBest.sum -gt ($BcChampSum + 1e-12))
 $moved=$false
 if($script:curve.Count -ge 2){
  $first=[double]$script:curve[0].sum
  $last=[double]$script:curve[$script:curve.Count-1].sum
  $peak=[double]$script:bestSum
  $moved=(($peak -gt ($first + 1e-12)) -or ($last -gt ($first + 1e-12)))
 }
 $report=@{
  success=($beatBc -and $losses -eq 0)
  mode=$Mode
  beat_bc_sum=$beatBc
  learning_moved=$moved
  best_sum=$finalBest.sum
  best_per=$finalBest.per
  best_policy=$script:bestPolicy
  bc_champ_sum=$BcChampSum
  bc_floor=$bcFloor
  wins_vs_floor=$wins
  losses_vs_floor=$losses
  curve=$script:curve
  note='BC eval-only; unrestricted adopt; success = best sum>BC and no floor losses'
 }
 $report | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $runRoot 'UNRESTRICTED_RESULT.json')
 if($report.success){
  Set-Content (Join-Path $runRoot 'UNRESTRICTED_SUCCESS.txt') ('best_sum={0}' -f $finalBest.sum)
  Write-Output ("UNRESTRICTED SUCCESS best_sum={0}" -f $finalBest.sum)
 } else {
  Set-Content (Join-Path $runRoot 'UNRESTRICTED_FAIL.txt') (('beat={0} moved={1} losses={2} best={3}' -f $beatBc,$moved,$losses,$finalBest.sum))
  Write-Output ("UNRESTRICTED FAIL: beat={0} moved={1} losses={2} best={3}" -f $beatBc,$moved,$losses,$finalBest.sum)
 }
}
finally {
 if($script:worker -and -not $script:worker.HasExited){
  New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP') | Out-Null
  $script:worker.WaitForExit(20000) | Out-Null
 }
}
Write-Output ("UNRESTRICTED run {0} finished. best={1}" -f $RunId,$script:bestPolicy)
