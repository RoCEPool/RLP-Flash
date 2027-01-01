# Run from the repository after materializing the model cache.
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
$old=$env:RLP_OFFLINE
try {
    $env:RLP_OFFLINE='1'
    $py=if(Test-Path '../.venv/Scripts/python.exe'){'../.venv/Scripts/python.exe'}else{'python.exe'}
    $tag='replay-'+(Get-Date -Format yyyyMMdd-HHmmss)
    & $py -B replay.py $tag
    if($LASTEXITCODE){throw 'Failed to reproduce offline'}
} finally {
    $env:RLP_OFFLINE=$old
    Pop-Location
}
