param([switch]$AtSignIn)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$python=(Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
$pythonw=Join-Path (Split-Path -Parent $python) 'pythonw.exe'
$manager=Join-Path $root 'cardinal_manager.py'
if(!(Test-Path -LiteralPath $pythonw) -or !(Test-Path -LiteralPath $manager)){throw 'The Python desktop runtime or Cardinal manager is missing.'}
$icon=Join-Path $root 'artifacts\cardinal-minecraft\cardinal-manager.ico'
if(!(Test-Path -LiteralPath $icon)){
    Add-Type -AssemblyName System.Drawing
    $bmp=[Drawing.Bitmap]::new(64,64)
    $g=[Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.TextRenderingHint=[Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $g.Clear([Drawing.Color]::Transparent)
    $plum=[Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(134,49,75))
    $ivory=[Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(255,245,227))
    $face=[Drawing.Font]::new('Segoe UI',39,[Drawing.FontStyle]::Bold,[Drawing.GraphicsUnit]::Pixel)
    $g.FillEllipse($plum,1,1,62,62);$g.DrawString('C',$face,$ivory,11,5)
    $handle=$bmp.GetHicon();$ico=[Drawing.Icon]::FromHandle($handle)
    $stream=[IO.File]::Create($icon)
    try{$ico.Save($stream)}finally{$stream.Dispose();$ico.Dispose();$face.Dispose();$plum.Dispose();$ivory.Dispose();$g.Dispose();$bmp.Dispose()}
}
$folder=if($AtSignIn){[Environment]::GetFolderPath('Startup')}else{[Environment]::GetFolderPath('DesktopDirectory')}
$shortcut=Join-Path $folder 'Cardinal Server Manager.lnk'
$arguments='"'+$manager+'"'
if($AtSignIn){$arguments+=' --serve'}
$shell=New-Object -ComObject WScript.Shell
$link=$shell.CreateShortcut($shortcut)
if((Test-Path -LiteralPath $shortcut) -and !$link.Arguments.Contains($manager)){throw 'A different shortcut already uses this name.'}
$link.TargetPath=$pythonw;$link.Arguments=$arguments;$link.WorkingDirectory=$root
$link.IconLocation=$icon+',0'
$link.Description=if($AtSignIn){'Start the Cardinal Manager host in the background at sign-in.'}else{'Manage the Minecraft server, Cardinal, brain, imagination and Open WebUI in one desktop window.'}
$link.Save()
$saved=$shell.CreateShortcut($shortcut)
if($saved.TargetPath -ne $pythonw -or $saved.Arguments -ne $arguments){throw 'The saved shortcut did not match the native application.'}
Write-Output $shortcut
