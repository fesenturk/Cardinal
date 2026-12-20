param([Parameter(Mandatory)][string]$Directory,[string]$OpenWebUI = 'F:\AI\Qwen-Web',[string[]]$VariantDirectory=@(),[switch]$Reload)
$ErrorActionPreference = 'Stop'
$path = (Resolve-Path -LiteralPath $Directory).Path
$models = @(foreach ($folder in (@($Directory)+$VariantDirectory)) {
    $resolved = (Resolve-Path -LiteralPath $folder).Path
    $config = Get-Content -Raw -LiteralPath (Join-Path $resolved 'config.json') | ConvertFrom-Json
    if ($config.architecture -ne 'cardinal-coupled-text-v1' -or !$config.model_id) {throw "Invalid Cardinal checkpoint at $resolved"}
    [pscustomobject]@{id=$config.model_id;directory=$resolved}
})
if (@($models.id | Select-Object -Unique).Count -ne $models.Count) { throw 'Each model requires a different ID.' }
$program = Join-Path $PSScriptRoot 'cardinal_serve.py'
$service = @{python=(Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
    directory=$path; models=$models; port=8083; workspace=$PSScriptRoot; training_lock=(Join-Path $PSScriptRoot 'artifacts\training.lock.json')}
$settingsFile = Join-Path $OpenWebUI 'config\cardinal-service.json'
$listener = Get-NetTCPConnection -State Listen -LocalPort $service.port -ErrorAction SilentlyContinue
if ($listener) {
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
    if ($owner.CommandLine -notlike "*$program*") { throw 'Port 8083 belongs to another program.' }
    $active = Invoke-RestMethod -Uri 'http://127.0.0.1:8083/health' -TimeoutSec 5
    $same = $active.directories -and @($active.directories.psobject.Properties).Count -eq $models.Count
    foreach ($entry in $models) {
        if (!$same -or $active.directories.($entry.id) -ne $entry.directory) { $same = $false; break }
    }
    if (!$same -or $Reload) {
        Stop-Process -Id $owner.ProcessId
        Wait-Process -Id $owner.ProcessId -Timeout 5 -ErrorAction SilentlyContinue
    }
}
$service | ConvertTo-Json | Set-Content -LiteralPath $settingsFile -Encoding utf8
$helper = Join-Path $OpenWebUI 'Start-Cardinal.ps1'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Start-Cardinal.ps1') -Destination $helper -Force
& $helper

$base = 'http://127.0.0.1:8080'
# Reuse the existing local WebUI provisioning account without duplicating its credential.
$installer = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'install-openwebui.ps1')
$match = [regex]::Match($installer, '(?m)^\$signin\s*=\s*''(?<body>\{[^\r\n]*\})''')
if (!$match.Success) { throw 'The local WebUI provisioner has no sign-in record.' }
$auth = Invoke-RestMethod -Uri "$base/api/v1/auths/signin" -Method Post -ContentType 'application/json' -Body $match.Groups['body'].Value
$headers = @{Authorization=('Bearer '+$auth.token)}
$current = Invoke-RestMethod -Uri "$base/openai/config" -Headers $headers
$urls = @($current.OPENAI_API_BASE_URLS)
$endpoint = 'http://127.0.0.1:8083/v1'
if ($endpoint -notin $urls) {
    $providers = @{}
    foreach ($p in $current.OPENAI_API_CONFIGS.psobject.Properties) { $providers[$p.Name]=$p.Value }
    $providers[[string]$urls.Count] = @{enable=$true;auth_type='none'}
    $changes = @{ENABLE_OPENAI_API=$true;OPENAI_API_BASE_URLS=$urls+@($endpoint)
        OPENAI_API_KEYS=@($current.OPENAI_API_KEYS)+@('');OPENAI_API_CONFIGS=$providers}
    Invoke-RestMethod -Uri "$base/openai/config/update" -Method Post -Headers $headers -ContentType 'application/json' `
        -Body ($changes|ConvertTo-Json -Depth 20) | Out-Null
}
$visible = (Invoke-RestMethod -Uri "$base/api/models?refresh=true" -Headers $headers).data
foreach ($entry in $models) {
    if ($entry.id -cnotin $visible.id) {throw "$($entry.id) was absent from the WebUI model picker after refresh."}
}
$launcher = Join-Path $OpenWebUI 'Start-Qwen-Web.ps1'
$source = Get-Content -LiteralPath $launcher -Raw
if (!$source.Contains('Start-Cardinal.ps1')) {
    $marker = 'if (!$Background) {'
    if ([regex]::Matches($source,[regex]::Escape($marker)).Count -ne 1) { throw 'The WebUI startup layout changed.' }
    $addition = @'
$cardinal = Join-Path $root 'Start-Cardinal.ps1'
if (Test-Path -LiteralPath $cardinal) {
    try { & $cardinal } catch { Write-Warning $_.Exception.Message }
}

'@
    $updated = $source.Replace($marker,$addition+$marker)
    $errors = $null
    [void][System.Management.Automation.Language.Parser]::ParseInput($updated,[ref]$null,[ref]$errors)
    if ($errors) { throw 'The revised startup script failed to parse.' }
    $backup = Join-Path $OpenWebUI 'config\Start-Qwen-Web.pre-cardinal.ps1'
    if (!(Test-Path -LiteralPath $backup)) { Copy-Item -LiteralPath $launcher -Destination $backup }
    Set-Content -LiteralPath $launcher -Value $updated -Encoding utf8 -NoNewline
}
$visible | Where-Object { $_.id -cin $models.id } | Select-Object id,name
