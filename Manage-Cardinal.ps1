param([Parameter(Mandatory)][ValidateSet('StartAll','StartCardinal','StopWorld','StopAll','ReloadController','ReloadInference')][string]$Action,
      [string]$OpenWebUI='F:\AI\Qwen-Web')
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$server=Join-Path $root 'artifacts\cardinal-minecraft\server'
$mutex=[Threading.Mutex]::new($false,'Local\JETCardinalServerManagement')
try { $owned=$mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owned=$true }
if(!$owned){$mutex.Dispose();throw 'Another Cardinal management action is running.'}

function Stop-WorldGracefully {
    $listener=Get-NetTCPConnection -State Listen -LocalPort 25565 -ErrorAction SilentlyContinue
    if(!$listener){return}
    $expected=[int](Get-Content -LiteralPath (Join-Path $server 'host-java.pid'))
    if($listener.OwningProcess -ne $expected){throw 'Another server owns the Minecraft port.'}
    & (Join-Path $root 'Start-Cardinal-Minecraft.ps1') -Stop
    Wait-Process -Id $expected -Timeout 90 -ErrorAction SilentlyContinue
    if(Get-Process -Id $expected -ErrorAction SilentlyContinue){throw 'Minecraft is still saving. Check the world log.'}
}
function Get-ResidentWorker([int]$Number,[string]$Script) {
    $listener=Get-NetTCPConnection -State Listen -LocalPort $Number -ErrorAction SilentlyContinue
    if(!$listener){return}
    $worker=Get-CimInstance Win32_Process -Filter ('ProcessId='+$listener.OwningProcess)
    if($worker.Name -ne 'python.exe' -or !$worker.CommandLine.Contains((Join-Path $root $Script))){throw "Port $Number belongs to another service."}
    return $worker
}
function Stop-ResidentService([int]$Number,[string]$Script) {
    $worker=Get-ResidentWorker $Number $Script
    if(!$worker){return}
    Stop-Process -Id $worker.ProcessId
    Wait-Process -Id $worker.ProcessId -Timeout 8 -ErrorAction SilentlyContinue
}
try {
    if($Action -eq 'ReloadInference'){
        $settings=Get-Content -Raw -LiteralPath (Join-Path $OpenWebUI 'config\cardinal-service.json') | ConvertFrom-Json
        if($settings.workspace -ne $root){throw 'The registered provider belongs to another workspace.'}
        Stop-ResidentService 8083 'cardinal_serve.py'
        & (Join-Path $OpenWebUI 'Start-Cardinal.ps1')
    }elseif($Action -eq 'ReloadController'){
        $current=Get-ResidentWorker 8084 'cardinal_world_serve.py'
        if($current){
            $key=(Get-Content -Raw -LiteralPath (Join-Path $root 'artifacts\cardinal-minecraft\bridge.key')).Trim()
            $saved=Invoke-RestMethod 'http://127.0.0.1:8084/minecraft/checkpoint' -Method Post -Headers @{'X-Cardinal-Bridge'=$key} -Body '{}' -ContentType 'application/json' -TimeoutSec 15
            if(!$saved.saved){throw 'The controller could not checkpoint the resident.'}
            $backup=Join-Path $root ('artifacts\cardinal-minecraft\backups\resident-before-reload-'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')+'.pt')
            Copy-Item -LiteralPath (Join-Path $root 'artifacts\cardinal-world\resident.pt') -Destination $backup
            Stop-ResidentService 8084 'cardinal_world_serve.py'
        }
        & (Join-Path $root 'Start-Cardinal-World.ps1') | Out-Null
        'Resident controller reloaded.'
    }elseif($Action -in @('StartAll','StartCardinal')){
        $settings=Get-Content -Raw -LiteralPath (Join-Path $OpenWebUI 'config\cardinal-service.json') | ConvertFrom-Json
        if($settings.workspace -ne $root){throw 'The installed inference provider points at another workspace.'}
        & (Join-Path $OpenWebUI 'Start-Cardinal.ps1')
        & (Join-Path $root 'Start-Cardinal-World.ps1') | Out-Null
        if($Action -eq 'StartAll'){
            & (Join-Path $root 'Start-Cardinal-Minecraft.ps1') | Out-Null
            $ready=$false
            $worldDeadline=[DateTime]::UtcNow.AddMinutes(3)
            while([DateTime]::UtcNow -lt $worldDeadline){
                try{$state=Invoke-RestMethod 'http://127.0.0.1:8084/state' -TimeoutSec 3
                    if($state.minecraft.connected -and $state.minecraft.frame.body_type -eq 'player'){$ready=$true;break}}
                catch{}
                Start-Sleep -Milliseconds 550
            }
            if(!$ready){throw 'The host was started. Cardinal is still waiting for the Minecraft player body.'}
            'Minecraft and Cardinal are ready.'
        }else{'Cardinal is ready.'}
    }else{
        Stop-WorldGracefully
        if($Action -eq 'StopAll'){
            if(Get-ResidentWorker 8084 'cardinal_world_serve.py'){
                $key=(Get-Content -Raw -LiteralPath (Join-Path $root 'artifacts\cardinal-minecraft\bridge.key')).Trim()
                $saved=Invoke-RestMethod 'http://127.0.0.1:8084/minecraft/checkpoint' -Method Post -Headers @{'X-Cardinal-Bridge'=$key} -Body '{}' -ContentType 'application/json' -TimeoutSec 15
                if(!$saved.saved){throw 'The resident has not acknowledged its save.'}
            }
            Stop-ResidentService 8084 'cardinal_world_serve.py'
            Stop-ResidentService 8083 'cardinal_serve.py'
            'World and resident saved. All three services stopped.'
        }else{'Minecraft stopped. The world has been saved.'}
    }
} finally { $mutex.ReleaseMutex();$mutex.Dispose() }
