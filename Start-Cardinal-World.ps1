param([switch]$Open)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$url='http://127.0.0.1:8084'
function Test-Courtyard {
    try {return (Invoke-RestMethod "$url/health" -TimeoutSec 2).service -eq 'cardinal-courtyard'}
    catch {return $false}
}
if (!(Test-Courtyard)) {
    if (Get-NetTCPConnection -LocalPort 8084 -State Listen -ErrorAction SilentlyContinue) {throw 'Port 8084 belongs to another service.'}
    $connected=Invoke-RestMethod 'http://127.0.0.1:8083/health' -TimeoutSec 5
    if (!$connected.directories.'Cardinal-M') {throw 'Install and start Cardinal-M on the local provider first.'}
    $logdir=Join-Path $root 'artifacts\cardinal-world'
    [void](New-Item -ItemType Directory -Path $logdir -Force)
    $previous=$env:PYTHONPATH
    try {
        $env:PYTHONPATH=Join-Path $root '.python-deps'
        $python=(Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
        $program=Join-Path $root 'cardinal_world_serve.py'
        $paperWorld=Join-Path $root 'artifacts\cardinal-minecraft\server\cardinal-world'
        $job=Start-Process -FilePath $python -ArgumentList @('-u',('"'+$program+'"'),'--paper-world',('"'+$paperWorld+'"')) -WorkingDirectory $root -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $logdir 'server.log') -RedirectStandardError (Join-Path $logdir 'server-errors.log')
    } finally {$env:PYTHONPATH=$previous}
    for($n=0;$n -lt 45;$n++) {if(Test-Courtyard){break};if($job.HasExited){break};Start-Sleep -Milliseconds 400}
    if(!(Test-Courtyard)){throw 'The courtyard did not start. See artifacts\cardinal-world\server-errors.log.'}
}
if($Open){Start-Process $url}
Write-Output $url
