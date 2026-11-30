param(
  [ValidateRange(1,99)][int]$RunId = 41,
  [int]$ProbeRollouts = 20,
  [int]$Epochs = 8,
  [double]$TdWeight = 1.0,
  [double]$LearningRate = 1e-5,
  [int]$PlateauBlocks = 3,
  [string]$InitWeights = '',
  [string]$OracleDemos = ''
)
# CPI online: Double-DQN (no CE-to-BC) + accept only if mean TU rises and
# every eval seed stays >= valid BC. Features 22-D, REJECT triage on.
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$python='C:\Users\dash\AppData\Local\Programs\Python\Python311\python.exe'
$runName=('p4_cpi_run{0:D2}' -f $RunId)
$runRoot=Join-Path $root (Join-Path 'outputs' $runName)
$legacyBc=Join-Path $root 'drl\outputs\fresh_candidate_bc.json'
$duelingBc=Join-Path $root 'drl\outputs\fresh_candidate_bc_dueling.json'
$evalSeeds=@(1301,1302,1303,1304,1305,1306,1307,1308,1309,1310,1311,1312)
$workerRoot=Join-Path $runRoot 'worker'
$script:worker=$null
$maxRollouts=$ProbeRollouts
$rng=[System.Random]::new($RunId * 7919)
$rolloutSeeds=[int[]](84001..84060)
for($i=$rolloutSeeds.Length-1;$i -gt 0;$i--){$j=$rng.Next($i+1);$tmp=$rolloutSeeds[$i];$rolloutSeeds[$i]=$rolloutSeeds[$j];$rolloutSeeds[$j]=$tmp}

New-Item -ItemType Directory -Force -Path $runRoot,(Join-Path $runRoot 'monitor'),(Join-Path $runRoot 'training')|Out-Null

# --- Build 22-D init (pad dueling BC) + optional finite oracle CE warmup ---
$init22=Join-Path $runRoot 'init_22d.json'
$srcInit= if($InitWeights){ $InitWeights } else { $duelingBc }
if(-not (Test-Path $srcInit)){ throw "missing init: $srcInit" }
& $python (Join-Path $root 'drl\expand_dueling_init_22d.py') '--init' $srcInit '--output' $init22
if($LASTEXITCODE -ne 0){ throw 'expand_dueling_init_22d failed' }
$warm=Join-Path $runRoot 'init_22d_warm.json'
$demoArg=@()
if($OracleDemos -and (Test-Path $OracleDemos)){ $demoArg=@('--demos', $OracleDemos) }
& $python (Join-Path $root 'drl\warmup_oracle_ce_22d.py') '--init' $init22 '--output' $warm '--epochs' 5 '--seed' $RunId @demoArg
if($LASTEXITCODE -ne 0){ throw 'oracle CE warmup failed' }
$script:weights=$warm
$script:champion=$warm
$script:champMean=$null
$script:bcPer=@{}
$script:noImproveStreak=0
$script:acceptedOnce=$false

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
function Invoke-Floor([int]$block,[string]$policyPath,[int[]]$seeds,[bool]$allowReject) {
 $tag=('floor_{0:D2}' -f $block)
 $done=Join-Path $workerRoot ("done_$tag.json")
 $failed=Join-Path $workerRoot ("failed_$tag.json")
 Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
 $job=@{kind='floor_validation';block=$block;weights_json=$policyPath.Replace('\','/');seeds=$seeds;fresh_allow_reject_triage=$allowReject}|ConvertTo-Json -Compress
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
 return ,@{mean=[double]$res.mean_tu; remote=[double]$res.mean_remote; per=$per}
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
   explore_profile='cpi_epsilon'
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
function Invoke-TdUpdate([int]$block) {
 $updateRoot=Join-Path $runRoot ("training\update{0:D2}" -f $block)
 New-Item -ItemType Directory -Force -Path $updateRoot|Out-Null
 $replay=Join-Path $updateRoot 'replay.npz'
 $policy=Join-Path $updateRoot 'policy.json'
 $report=Join-Path $updateRoot 'optimizer_updates.json'
 Copy-Item -LiteralPath $script:weights -Destination (Join-Path $updateRoot 'input_policy.json') -Force
 & $python (Join-Path $root 'drl\build_fresh_p4_replay.py') '--source' (Join-Path $runRoot 'rollouts') '--output' $replay '--terminal-tu-beta' '0.1' *> (Join-Path $updateRoot 'replay_build.log')
 if($LASTEXITCODE -ne 0){ throw "replay build failed at update $block" }
 $globalUpdateStart = ($block - 1) * $Epochs
 & $python (Join-Path $root 'drl\train_fresh_p4_ddqn.py') `
   '--seed' (200000*$RunId+$block) '--replay' $replay '--init' $script:weights `
   '--output' $policy '--report' $report '--checkpoint-dir' (Join-Path $updateRoot 'optimizer_checkpoints') `
   '--checkpoint-every' $Epochs '--epochs' $Epochs `
   '--global-update-start' $globalUpdateStart '--total-updates' 480 `
   '--bc-weight' '0' '--anchor-weight' '0' `
   '--td-weight' "$TdWeight" '--lr' "$LearningRate" '--cql-alpha' '0.0' *> (Join-Path $updateRoot 'train.log')
 if($LASTEXITCODE -ne 0){ throw "DDQN update $block failed" }
 return ,$policy
}
function Test-CpiAccept([hashtable]$bc,[hashtable]$champ,[hashtable]$cand) {
 $reasons=@()
 if($cand.mean + 1e-12 -le $champ.mean){ $reasons += ("mean={0}<=champ={1}" -f $cand.mean,$champ.mean) }
 foreach($s in $evalSeeds){
  $key="$s"
  if(-not $cand.per.ContainsKey($key)){ $reasons += "missing_seed_$s"; continue }
  if($cand.per[$key] + 1e-12 -lt $bc.per[$key]){
   $reasons += ("seed{0}={1}<bc={2}" -f $s,$cand.per[$key],$bc.per[$key])
  }
 }
 return @{ok=($reasons.Count -eq 0); reasons=$reasons}
}

@{architecture='dueling_ddqn';campaign='cpi_double_dqn_bc_dominance';run_id=$RunId;
  input_dim=22; td_weight=$TdWeight; bc_weight=0; anchor_weight=0; lr=$LearningRate;
  epsilon=0.1; explore_profile='cpi_epsilon'; fresh_allow_reject_triage=$true;
  terminal_tu_beta=0.1; eval_seeds=$evalSeeds; plateau_blocks=$PlateauBlocks;
  init=$srcInit; success='mean>BC_mean AND all seeds >= BC; CPI accept mean>champ'}|
  ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runRoot 'run_manifest.json')

try {
 Start-Worker
 $bcLock=Join-Path $runRoot 'bc_baseline.json'
 $champLock=Join-Path $runRoot 'champ0.json'
 if(Test-Path $bcLock){
  $bcDoc=Get-Content $bcLock -Raw | ConvertFrom-Json
  $script:bcPer=@{}; foreach($p in $bcDoc.per.PSObject.Properties){ $script:bcPer[$p.Name]=[double]$p.Value }
  $bcMean=[double]$bcDoc.mean
  Write-Output ("CPI RESUME: BC mean={0}" -f $bcMean)
 } else {
  Write-Output 'CPI: greedy BC baseline on eval suite...'
  $bcMon=Invoke-Floor 0 $legacyBc $evalSeeds $false
  $script:bcPer=$bcMon.per
  $bcMean=$bcMon.mean
  @{mean=$bcMean; per=$bcMon.per} | ConvertTo-Json -Depth 5 | Set-Content $bcLock
  Write-Host ("CPI BC mean={0} per={1}" -f $bcMean,(($evalSeeds | ForEach-Object { "$_=$($bcMon.per["$_"])" }) -join ','))
  Write-Monitor @{block=0; kind='bc_baseline'; mean_tu=$bcMean; per=$bcMon.per}
 }

 if(Test-Path $champLock){
  $chDoc=Get-Content $champLock -Raw | ConvertFrom-Json
  $champMon=@{mean=[double]$chDoc.mean; per=@{}; remote=0.0}
  foreach($p in $chDoc.per.PSObject.Properties){ $champMon.per[$p.Name]=[double]$p.Value }
  $script:champMean=$champMon.mean
  if($chDoc.policy){ $script:champion=[string]$chDoc.policy; $script:weights=$script:champion }
  Write-Output ("CPI RESUME: champ0 mean={0}" -f $script:champMean)
 } else {
  Write-Output 'CPI: greedy champion (22-D init) on eval suite...'
  $champMon=Invoke-Floor 1 $script:champion $evalSeeds $true
  $script:champMean=$champMon.mean
  @{mean=$champMon.mean; per=$champMon.per; policy=$script:champion} | ConvertTo-Json -Depth 5 | Set-Content $champLock
  Write-Host ("CPI champ0 mean={0}" -f $script:champMean)
  Write-Monitor @{block=1; kind='champion0'; mean_tu=$champMon.mean; per=$champMon.per; decision='baseline'}
  $script:weights=$script:champion
 }

 $resumeRollout=0
 for($r=1;$r -le $maxRollouts;$r++){
  if(Test-Path (Join-Path $runRoot ("rollouts\rollout{0:D3}\COMPLETE.mat" -f $r))){ $resumeRollout=$r } else { break }
 }
 if($resumeRollout -gt 0){ Write-Output ("CPI RESUME rollouts through {0}" -f $resumeRollout) }

 for($rollout=1;$rollout -le $maxRollouts;$rollout++){
  if($rollout -le $resumeRollout){
   if(($rollout % 5) -ne 0){ continue }
   # Skip re-train if this block already has a final decision logged; else run update on existing rollouts.
   $upd=Join-Path $runRoot ("training\update{0:D2}" -f ([int]($rollout/5)))
   if((Test-Path (Join-Path $upd 'policy.json')) -or (Test-Path (Join-Path $upd 'REJECTED.txt'))){ continue }
  } else {
   Invoke-Rollout $rollout
  }
  if(($rollout % 5) -ne 0){ continue }
  $block=[int]($rollout/5) + 1  # training blocks start at 2 in floor numbering after baselines
  $floorBlock=10 + $block
  $candPol=Invoke-TdUpdate $block
  $candMon=Invoke-Floor $floorBlock $candPol $evalSeeds $true
  $gate=Test-CpiAccept @{per=$script:bcPer; mean=$bcMean} @{per=$champMon.per; mean=$script:champMean} $candMon
  if($gate.ok){
   Write-Host ("CPI ACCEPT B{0} mean {1} -> {2}" -f $block,$script:champMean,$candMon.mean)
   Write-Monitor @{block=$block; mean_tu=$candMon.mean; per=$candMon.per; decision='accept'; reasons=@()}
   $script:champion=$candPol
   $script:weights=$candPol
   $script:champMean=$candMon.mean
   $champMon=$candMon
   $script:noImproveStreak=0
   $script:acceptedOnce=$true
   Copy-Item $candPol (Join-Path $runRoot 'champion_policy.json') -Force
  } else {
   Write-Host ("CPI REJECT B{0}: {1}" -f $block,($gate.reasons -join '; '))
   Write-Monitor @{block=$block; mean_tu=$candMon.mean; per=$candMon.per; decision='reject'; reasons=$gate.reasons}
   $script:weights=$script:champion
   $script:noImproveStreak++
   $bad=Join-Path $runRoot ("training\update{0:D2}" -f $block)
   Set-Content (Join-Path $bad 'REJECTED.txt') ($gate.reasons -join "`n")
   if($script:noImproveStreak -ge $PlateauBlocks){
    Write-Output ("CPI plateau after {0} non-improving blocks — stop." -f $PlateauBlocks)
    break
   }
  }
 }

 # Success vs BC
 $dom=$true; $wins=0; $losses=0
 foreach($s in $evalSeeds){
  $d=$champMon.per["$s"] - $script:bcPer["$s"]
  if($d -lt -1e-12){ $dom=$false; $losses++ }
  elseif($d -gt 1e-12){ $wins++ }
 }
 $beatMean=($script:champMean -gt $bcMean)
 # DRL success requires at least one CPI-accepted TD update (not init/warmup alone).
 $ok=($dom -and $beatMean -and $script:acceptedOnce)
 $report=@{
   success=$ok; champion_mean=$script:champMean; bc_mean=$bcMean;
   dominate_bc=$dom; beat_bc_mean=$beatMean; cpi_accepted_once=$script:acceptedOnce;
   wins_vs_bc=$wins; losses_vs_bc=$losses;
   champion_policy=$script:champion; bc_per=$script:bcPer; champ_per=$champMon.per
 }
 $report | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runRoot 'CPI_RESULT.json')
 if($ok){
  Set-Content (Join-Path $runRoot 'CPI_SUCCESS.txt') 'CPI accept + mean>BC + lose-nowhere'
  Write-Output ("CPI SUCCESS mean {0} > BC {1}; wins={2} losses={3}" -f $script:champMean,$bcMean,$wins,$losses)
 } else {
  Set-Content (Join-Path $runRoot 'CPI_FAIL.txt') (("dominate={0} beat_mean={1} accepted={2} wins={3} losses={4}" -f $dom,$beatMean,$script:acceptedOnce,$wins,$losses))
  Write-Output ("CPI FAIL: DRL did not improve under dominance (dominate={0} beat_mean={1} accepted={2})" -f $dom,$beatMean,$script:acceptedOnce)
 }
} finally {
 New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP')|Out-Null
 if($script:worker){ $script:worker.WaitForExit(15000)|Out-Null; if(-not $script:worker.HasExited){ Stop-Process -Id $script:worker.Id -Force } }
}
Write-Output ("CPI run {0} finished. champion={1}" -f $RunId,$script:champion)
