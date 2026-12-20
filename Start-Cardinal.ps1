$ErrorActionPreference = 'Stop'
$service = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'config\cardinal-service.json') | ConvertFrom-Json
$healthUrl = "http://127.0.0.1:$($service.port)/health"
function Test-Cardinal {
    try {
        $state = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        if ($state.directory -ne $service.directory -or !$state.directories) {return $false}
        $entries = @($state.directories.psobject.Properties)
        if ($entries.Count -ne $service.models.Count) {return $false}
        foreach ($entry in $service.models) {
            if ($state.directories.($entry.id) -ne $entry.directory) {return $false}
        }
        return $true
    } catch { return $false }
}
function Start-Courtyard {
    $world = Join-Path $service.workspace 'Start-Cardinal-World.ps1'
    if ('Cardinal-M' -cin $service.models.id -and (Test-Path -LiteralPath $world)) {
        try { & $world | Out-Null } catch { Write-Warning $_.Exception.Message }
    }
}
if (Test-Cardinal) { Start-Courtyard; return }
if (Get-NetTCPConnection -State Listen -LocalPort $service.port -ErrorAction SilentlyContinue) {
    throw "The Cardinal port $($service.port) is occupied by a different service."
}
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $service.workspace '.python-deps'
    $script = Join-Path $service.workspace 'cardinal_serve.py'
    $arguments = @('-u',('"' + $script + '"'),'--directory',('"' + $service.directory + '"'),
                   '--port',$service.port,'--training-lock',('"' + $service.training_lock + '"'))
    foreach ($entry in ($service.models | Select-Object -Skip 1)) {
        $arguments += @('--variant-directory',('"' + $entry.directory + '"'))
    }
    $process = Start-Process -FilePath $service.python -ArgumentList $arguments -WindowStyle Hidden -PassThru `
        -WorkingDirectory $service.workspace -RedirectStandardOutput (Join-Path $PSScriptRoot 'logs\cardinal.stdout.log') `
        -RedirectStandardError (Join-Path $PSScriptRoot 'logs\cardinal.stderr.log')
} finally { $env:PYTHONPATH = $previous }
for ($attempt = 0; $attempt -lt 40; $attempt++) {
    if (Test-Cardinal) { Start-Courtyard; return }
    if ($process.HasExited) { break }
    Start-Sleep -Milliseconds 500
}
throw 'Cardinal failed to start. See logs\cardinal.stderr.log.'
