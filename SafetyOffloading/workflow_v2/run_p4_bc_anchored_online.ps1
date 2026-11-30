param(
  [ValidateRange(1,99)][int]$RunId = 24,
  [switch]$UsePbrs,
  [double]$BcWeight = 0.5,
  [int]$ProbeRollouts = 20,
  [switch]$ContinueFull
)
# Literature-backed offline->online fine-tune from valid BC (Adaptive BC / TD3+BC style):
#   - init = BC
#   - decaying BC retention in the loss (--bc-weight, already in train_fresh_p4_ddqn)
#   - light epsilon, no coverage scramble
#   - PBRS for credit assignment
#   - NO hard weight revert floor (organic learning)
#   - monitor headroom {1301,1303}; KILL after probe if collapsed / not nondecreasing
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_corrected_run{0:D2}' -f $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$script:weights=Join-Path $root 'drl\outputs\fresh_candidate_bc.json'
$bcTu=@{ '1301'=19.0; '1303'=13.0 }
$bcMean=(($bcTu['1301']+$bcTu['1303'])/2.0)
$workerRoot=Join-Path $runRoot 'worker'
$worker=$null
$totalUpdates=480
$maxRollouts= if($ContinueFull){60}else{$ProbeRollouts}
$rng=[System.Random]::new($RunId * 7919)
$rolloutSeeds=[int[]](83001..83060)
for($i=$rolloutSeeds.Length-1;$i -gt 0;$i--){$j=$rng.Next($i+1);$tmp=$rolloutSeeds[$i];$rolloutSeeds[$i]=$rolloutSeeds[$j];$rolloutSeeds[$j]=$tmp}

if(-not (Test-Path $script:weights)){ throw "BC checkpoint missing: $($script:weights)" }
New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'monitor')|Out-Null

function Write-Timing([string]$kind,[int]$id,[double]$seconds) {
 [pscustomobject]@{utc=(Get-Date).ToUniversalTime().ToString('o');kind=$kind;id=$id;seconds=$seconds}|ConvertTo-Json -Compress|Add-Content (Join-Path $runRoot 'timings.jsonl')
}
function Write-Monitor($obj) {
 $obj | ConvertTo-Json -Compress | Add-Content (Join-Path $runRoot 'headroom_monitor.jsonl')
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
function Invoke-HeadroomMonitor([int]$block,[string]$policyPath) {
 # Reuse floor probe MATLAB path; results go under floor/ but we treat as monitor-only.
 $tag=('floor_{0:D2}' -f $block)
 $done=Join-Path $workerRoot ("done_$tag.json")
 $failed=Join-Path $workerRoot ("failed_$tag.json")
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $job=@{kind='floor_validation';block=$block;weights_json=$policyPath.Replace('\','/')}|ConvertTo-Json -Compress
 $tmp=Join-Path $workerRoot 'job.tmp'; $jobPath=Join-Path $workerRoot 'job.json'
 Set-Content -LiteralPath $tmp -Value $job -NoNewline; Move-Item -LiteralPath $tmp -Destination $jobPath -Force
 $watch=[System.Diagnostics.Stopwatch]::StartNew()
 while(!(Test-Path $done)){
  if(Test-Path $failed){ throw "headroom monitor block $block failed: $(Get-Content $failed -Raw)" }
  if($script:worker.HasExited){ throw "worker exited during headroom monitor $block" }
  Start-Sleep -Milliseconds 200
 }
 $watch.Stop(); Write-Timing 'headroom_monitor' $block $watch.Elapsed.TotalSeconds
 $resPath=Join-Path $runRoot ("floor\block{0:D2}\floor_results.json" -f $block)
 if(-not (Test-Path $resPath)){ throw "missing monitor results $resPath" }
 # Also copy into monitor/
 $monDir=Join-Path $runRoot ("monitor\block{0:D2}" -f $block)
 New-Item -ItemType Directory -Force -Path $monDir | Out-Null
 Copy-Item $resPath (Join-Path $monDir 'headroom_results.json') -Force
 $res=Get-Content $resPath -Raw | ConvertFrom-Json
 $per=@{}
 foreach($row in $res.results){ $per["$($row.seed)"]=[double]$row.tu }
 $mean=[double]$res.mean_tu
 $remote=[double]$res.mean_remote
 $aboveBc=($per['1301'] -gt $bcTu['1301']) -and ($per['1303'] -gt $bcTu['1303'])
 $geBc=($per['1301'] -ge $bcTu['1301']) -and ($per['1303'] -ge $bcTu['1303'])
 Write-Monitor @{block=$block; mean_tu=$mean; mean_remote=$remote; tu_1301=$per['1301']; tu_1303=$per['1303']; above_bc=$aboveBc; ge_bc=$geBc; policy=$policyPath}
 Write-Output ("Run {0}: monitor B{1} headroom mean={2} (1301={3},1303={4}) remote={5} ge_bc={6}" -f $RunId,$block,$mean,$per['1301'],$per['1303'],$remote,$geBc)
 return @{mean=$mean; remote=$remote; per=$per; above_bc=$aboveBc; ge_bc=$geBc}
}
function Test-ProbeContinue([hashtable]$b0,[hashtable]$b2,[hashtable]$b4) {
 # Kill unless: remote alive, mean nondecreasing B0->B2->B4 (allow tiny noise 0.5), and B4 mean >= BC mean.
 $reasons=@()
 if($b4.remote -lt 1){ $reasons += 'remote_collapsed' }
 if($b4.mean + 1e-9 -lt $bcMean){ $reasons += ("b4_mean={0}<bc_mean={1}" -f $b4.mean,$bcMean) }
 if($b2.mean + 0.5 -lt $b0.mean){ $reasons += ("b2<{0} not nondec vs b0={1}" -f $b2.mean,$b0.mean) }
 if($b4.mean + 0.5 -lt $b2.mean){ $reasons += ("b4={0} not nondec vs b2={1}" -f $b4.mean,$b2.mean) }
 return @{ok=($reasons.Count -eq 0); reasons=$reasons}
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
 $replayLog=Join-Path $updateRoot 'replay_build.log'
 $trainLog=Join-Path $updateRoot 'train.log'
 # Redirect native stdout so callers ($pol = Invoke-Update) do not capture
 # training JSON lines as part of the returned policy path.
 & $python (Join-Path $root 'drl\build_fresh_p4_replay.py') @replayArgs *> $replayLog
 if($LASTEXITCODE -ne 0){ throw "replay build failed at update $update" }
 & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
   '--seed' (100000*$RunId+$update) '--replay' $replay '--init' $script:weights `
   '--output' $policy '--report' $report '--checkpoint-dir' $checkpoints `
   '--checkpoint-every' $epochs '--epochs' $epochs `
   '--global-update-start' $globalUpdateStart '--total-updates' $totalUpdates `
   '--bc-weight' "$BcWeight" '--cql-alpha' '0.0' *> $trainLog
 if($LASTEXITCODE -ne 0){ throw "DDQN update $update failed" }
 $watch.Stop(); Write-Timing 'optimizer_block' $update $watch.Elapsed.TotalSeconds
 # Always propagate (organic learning — no revert clamp).
 $script:weights=$policy
 # Write-Output would also pollute the return stream — use information stream.
 Write-Host ("Run {0}: update {1} wrote {2}" -f $RunId,$update,$policy)
 return ,$policy
}

@{architecture='dueling_ddqn';executor='persistent_matlab_worker';run_id=$RunId;
  campaign='bc_anchored_online_adaptive_bc_style';
  init_weights=$script:weights; bc_weight=$BcWeight; cql_alpha=0.0;
  explore_profile='light_epsilon';epsilon=0.05;coverage_rate=0;
  pbrs=[bool]$UsePbrs; hard_floor=$false;
  headroom_seeds=@(1301,1303); bc_baseline=$bcTu; bc_mean=$bcMean;
  probe_rollouts=$ProbeRollouts; max_rollouts=$maxRollouts;
  kill_rule='after_B4: remote>0, mean nondecreasing B0->B2->B4 (tol 0.5), B4 mean>=BC mean'}|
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

$mon=@{0=$null;2=$null;4=$null}
try {
 Start-Worker
 Write-Output 'Monitor B0 = greedy BC init on headroom...'
 $mon[0]=Invoke-HeadroomMonitor 0 $script:weights

 for($rollout=1;$rollout -le $maxRollouts;$rollout++){
  if($rollout -le $resumeRollout){
   if(($rollout%5)-eq 0){
    $block=[int]($rollout/5)
    if($block -le $resumeBlock){ continue }
    $pol=Invoke-Update $block 40
    $m=Invoke-HeadroomMonitor $block $pol
    if($block -in @(2,4)){ $mon[$block]=$m }
   }
   continue
  }
  Invoke-Rollout $rollout
  if(($rollout%5)-eq 0){
   $block=[int]($rollout/5)
   $pol=Invoke-Update $block 40
   $m=Invoke-HeadroomMonitor $block $pol
   if($block -in @(2,4)){ $mon[$block]=$m }
   if($block -eq 4 -and -not $ContinueFull){
    # Ensure we have B2 monitor (if resume skipped it, re-read file)
    if($null -eq $mon[2]){
     $p2=Join-Path $runRoot 'monitor\block02\headroom_results.json'
     if(Test-Path $p2){
      $r=Get-Content $p2 -Raw|ConvertFrom-Json
      $mon[2]=@{mean=[double]$r.mean_tu; remote=[double]$r.mean_remote}
     }
    }
    $gate=Test-ProbeContinue $mon[0] $mon[2] $mon[4]
    Write-Monitor @{block=4; decision=($(if($gate.ok){'probe_pass'}else{'probe_kill'})); reasons=$gate.reasons}
    if(-not $gate.ok){
     Write-Output ("PROBE KILL after B4: {0}" -f ($gate.reasons -join '; '))
     Set-Content (Join-Path $runRoot 'PROBE_KILL.txt') ($gate.reasons -join "`n")
     throw ("Probe kill: " + ($gate.reasons -join '; '))
    }
    Write-Output 'PROBE PASS at B4. Re-run with -ContinueFull to extend to 60 rollouts.'
    Set-Content (Join-Path $runRoot 'PROBE_PASS.txt') 'B4 headroom gate passed'
   }
  }
 }
 if($ContinueFull -or $maxRollouts -ge 60){
  & $python (Join-Path $root 'drl\evaluate_dueling_convergence.py') '--run-root' $runRoot '--output' (Join-Path $runRoot 'convergence_diagnostics.json')
 }
} finally {
 New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP')|Out-Null
 if($script:worker){ $script:worker.WaitForExit(15000)|Out-Null; if(-not $script:worker.HasExited){ Stop-Process -Id $script:worker.Id -Force } }
}
Write-Output ("Run {0} finished (max_rollouts={1}). weights={2}" -f $RunId,$maxRollouts,$script:weights)
