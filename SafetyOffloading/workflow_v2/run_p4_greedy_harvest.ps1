param(
  [Parameter(Mandatory=$true)][string]$WeightsJson,
  [Parameter(Mandatory=$true)][string]$OutName,
  [int[]]$Seeds = @(1301,1302,1303,1401,1402,1403,1501,1502,1503,1601,1602,1603)
)
$ErrorActionPreference='Stop'
$root='C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2'
$runRoot=Join-Path $root (Join-Path 'outputs' $OutName)
$workerRoot=Join-Path $runRoot 'worker'
New-Item -ItemType Directory -Force -Path $runRoot,$workerRoot|Out-Null
Get-Process MATLAB,matlab -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
Remove-Item -LiteralPath (Join-Path $workerRoot 'READY'),(Join-Path $workerRoot 'STOP'),(Join-Path $workerRoot 'job.json') -Force -ErrorAction SilentlyContinue
$wrapper=Join-Path $root 'run_p4_matlab_worker.ps1'
$worker=Start-Process -FilePath 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',$wrapper,'-RunName',$OutName,'-WorkerRoot',$workerRoot) -WindowStyle Hidden -RedirectStandardOutput (Join-Path $workerRoot 'matlab.log') -RedirectStandardError (Join-Path $workerRoot 'matlab.error.log') -PassThru
$worker.Id | Set-Content (Join-Path $workerRoot 'worker.pid')
$deadline=(Get-Date).AddMinutes(3)
while(!(Test-Path (Join-Path $workerRoot 'READY'))){ if((Get-Date)-gt $deadline){ throw 'worker not ready' }; Start-Sleep -Milliseconds 250 }

$wpath=$WeightsJson.Replace('\','/')
$results=@()
try {
  for($i=0;$i -lt $Seeds.Count;$i++){
    $seed=$Seeds[$i]
    $block=$i+1
    # Worker tags floor jobs as done_floor_XX.json (not harvest_XX).
    $done=Join-Path $workerRoot ('done_floor_{0:D2}.json' -f $block)
    $failed=Join-Path $workerRoot ('failed_floor_{0:D2}.json' -f $block)
    Remove-Item -LiteralPath $done,$failed -Force -ErrorAction SilentlyContinue
    # Reuse floor_validation machinery one seed at a time into harvest/blockXX
    $job=@{kind='floor_validation';block=$block;weights_json=$wpath;seeds=@($seed)} | ConvertTo-Json -Compress
    $tmp=Join-Path $workerRoot 'job.tmp'; Set-Content -LiteralPath $tmp -Value $job -NoNewline
    Move-Item -LiteralPath $tmp -Destination (Join-Path $workerRoot 'job.json') -Force
    while(!(Test-Path $done)){
      if(Test-Path $failed){ throw "harvest seed $seed failed: $(Get-Content $failed -Raw)" }
      if($worker.HasExited){ throw "worker exited during harvest seed $seed" }
      Start-Sleep -Milliseconds 300
    }
    $sum=Join-Path $runRoot ("floor\block{0:D2}\seed{1}\workflow_v2\summary.json" -f ($i+1),$seed)
    $tu=$null; $remote=$null
    if(Test-Path $sum){
      $j=Get-Content $sum -Raw | ConvertFrom-Json
      $tu=[double]$j.total_value; $remote=[double]$j.n_remote_stages_done
    }
    $results += [pscustomobject]@{seed=$seed; tu=$tu; remote=$remote}
    Write-Output ("harvest seed={0} tu={1} remote={2}" -f $seed,$tu,$remote)
  }
} finally {
  New-Item -ItemType File -Force -Path (Join-Path $workerRoot 'STOP')|Out-Null
  $worker.WaitForExit(20000)|Out-Null
  if(-not $worker.HasExited){ Stop-Process -Id $worker.Id -Force }
}
$results | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $runRoot 'harvest_results.json')
Write-Output ("HARVEST_DONE n={0} mean_tu={1}" -f $results.Count,(($results | Measure-Object tu -Average).Average))
