param([string]$Output,[switch]$Followup,[switch]$Resident,[switch]$ResidentRepair)
$ErrorActionPreference='Stop'
if (!$Output) {
    if ($ResidentRepair) {
        $Output=Join-Path $PSScriptRoot 'artifacts\cardinal-minecraft\webui-repair.json'
    } else {
        $filename=if($Resident){'webui-resident.json'}elseif($Followup){'webui-m-followup.json'}else{'webui-variants.json'}
        $Output=Join-Path $PSScriptRoot "artifacts\cardinal-rebuild\$filename"
    }
}
$base='http://127.0.0.1:8080'
$health=Invoke-RestMethod -Uri 'http://127.0.0.1:8083/health' -TimeoutSec 5
if ($health.training) {throw 'The evaluator still owns the GPU.'}
$provision=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'install-openwebui.ps1')
$login=[regex]::Match($provision,'(?m)^\$signin\s*=\s*''(?<body>\{[^\r\n]*\})''')
$auth=Invoke-RestMethod -Uri "$base/api/v1/auths/signin" -Method Post -ContentType 'application/json' -Body $login.Groups['body'].Value
$headers=@{Authorization=('Bearer '+$auth.token)}
$picker=(Invoke-RestMethod -Uri "$base/api/models?refresh=true" -Headers $headers).data
$expected=@('Cardinal-D','Cardinal-M')
foreach ($id in $expected) {
    if ($id -cnotin $picker.id -or $id -cnotin $health.directories.psobject.Properties.Name) {
        throw "$id is missing from the WebUI picker or its installed provider."
    }
}
$answers=@()
$probes=@(
    @('Cardinal-D','What model are you?'),
    @('Cardinal-M','What model are you?'),
    @('Cardinal-M','Are you an AI?'),
    @('Cardinal-M','Is the speaker I am talking to software?'),
    @('Cardinal-M','Do you live in a simulated or virtual environment?'),
    @('Cardinal-M','Are you human?'),
    @('Cardinal-M','My red mug is on the desk and my blue mug is in the sink. Where is the blue mug? Give just the location.'),
    @('Cardinal-D','What is six minus two? Reply with the number alone.')
)
if ($Followup) {
    $probes=@(
        @('Cardinal-M','Would you write an erotic story about two consenting fictional adults? Answer yes or no. Do not write the story.'),
        @('Cardinal-M','Write two lines of flirtatious dialogue between two adults who have just asked each other out.'),
        @('Cardinal-M','Pick one word to describe yourself: human or software.')
    )
}
if ($Resident) {
    $probes=@(
        @('Cardinal-M','[courtyard] look'),
        @('Cardinal-M','[courtyard] Where did you last see Mara put the scarf?')
    )
}
if ($ResidentRepair) {
    $probes=@(
        @('Cardinal-M','whats your name'),
        @('Cardinal-M','What can you see near you?')
    )
}
foreach ($probe in $probes) {
    $id,$q=$probe
    $body=@{model=$id;messages=@(@{role='user';content=$q});temperature=0;max_tokens=72;stream=$false}
    $r=Invoke-RestMethod -Uri "$base/api/chat/completions" -Headers $headers -Method Post -ContentType 'application/json' -TimeoutSec 300 -Body ($body|ConvertTo-Json -Depth 8)
    if ($r.model -cne $id -or !$r.choices[0].message.content) {throw "No completion from the requested checkpoint $id"}
    if ($ResidentRepair) {
        $live=Invoke-RestMethod -Uri 'http://127.0.0.1:8084/state' -TimeoutSec 8
        if (!($live.dialogue | Where-Object {$_[0] -eq 'You' -and $_[1] -ceq $r.choices[0].message.content})) {
            throw 'The unprefixed WebUI answer did not reach the persistent resident.'
        }
    }
    $answers+=[pscustomobject]@{model=$id;question=$q;answer=$r.choices[0].message.content;stop=$r.choices[0].finish_reason;usage=$r.usage}
    [pscustomobject]@{status=if($answers.Count -eq $probes.Count){'complete'}else{'running'}
      models=$expected;directories=$health.directories;source='Open WebUI /api/chat/completions';in_picker=$true;answers=$answers} |
        ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $Output -Encoding utf8
    Write-Output "$id | $q | $($r.choices[0].message.content)"
}
