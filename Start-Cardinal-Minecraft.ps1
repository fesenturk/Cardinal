param([switch]$Verify,[switch]$Stop,[switch]$Client)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$lab=Join-Path $root 'artifacts\cardinal-minecraft'
$server=Join-Path $lab 'server'
$port=Get-NetTCPConnection -State Listen -LocalPort 25565 -ErrorAction SilentlyContinue
if ($Stop) {
    if ($port) {
        $owner=Get-CimInstance Win32_Process -Filter ('ProcessId='+$port.OwningProcess)
        $hostPid=Get-Content -LiteralPath (Join-Path $server 'host-java.pid') -ErrorAction SilentlyContinue
        if ($owner.Name -ne 'java.exe' -or [string]$owner.ProcessId -ne $hostPid) {throw 'The listener belongs to another process.'}
        [IO.File]::WriteAllText((Join-Path $server 'stop.request'),'stop')
    }
    return
}
& (Join-Path $root 'Start-Cardinal-World.ps1') | Out-Null
if (!$port) {
    $script=Join-Path $root 'minecraft\local_server.py'
    $python=(Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
    if (-not (Test-Path -LiteralPath (Join-Path $server 'plugins\CardinalBridge.jar'))) {throw 'Build the server and plugin using minecraft/local_server.py first.'}
    $existing=Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {$_.CommandLine -and $_.CommandLine.Contains($script) -and $_.CommandLine -match '\srun\s*$'}
    if (!$existing) {
        $p=Start-Process -FilePath $python -ArgumentList @('-u',('"'+$script+'"'),'run') -WindowStyle Hidden -PassThru -WorkingDirectory $root -RedirectStandardOutput (Join-Path $lab 'host.log') -RedirectStandardError (Join-Path $lab 'host-errors.log')
        Write-Output ("World host started (PID "+$p.Id+").")
    }
} else {
    $hostPid=Get-Content -LiteralPath (Join-Path $server 'host-java.pid') -ErrorAction SilentlyContinue
    if ([string]$port.OwningProcess -ne $hostPid) {throw 'Another service owns port 25565.'}
}
if ($Verify) {[IO.File]::WriteAllText((Join-Path $server 'plugins\CardinalBridge\verify.once'),'trial')}
if ($Client) {
    $launcher=Get-StartApps | Where-Object {$_.Name -eq 'Minecraft Launcher' -and $_.AppID -like '*!*'} | Select-Object -First 1
    if ($launcher) {
        Start-Process -FilePath explorer.exe -ArgumentList ('shell:AppsFolder\'+$launcher.AppID)
    } else {
        $client=Join-Path $lab 'installers\launcher\Minecraft Launcher\MinecraftLauncher.exe'
        Start-Process -FilePath $client -WorkingDirectory (Split-Path -Parent $client)
    }
}
$distribution=Get-Content -Raw -LiteralPath (Join-Path $server 'distribution.json') | ConvertFrom-Json
Write-Output ("Minecraft Java Edition "+$distribution.game+" at 127.0.0.1:25565")
