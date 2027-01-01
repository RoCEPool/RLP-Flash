param([ValidateRange(64,1920)][int]$Slots=1920,[ValidateRange(0,300)][int]$Bonus=100)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $py=if(Test-Path '../.venv/Scripts/python.exe'){'../.venv/Scripts/python.exe'}else{'python.exe'}
    $tag='replay-'+(Get-Date -Format yyyyMMdd-HHmmss)
    & $py -B run.py --tag $tag --cap $Slots --bonus $Bonus
    if($LASTEXITCODE){throw 'Inference failed'}
    & $py -B -c "from audit import audit;import sys;print(audit(sys.argv[1]))" $tag
    if($LASTEXITCODE){throw 'Audit failed'}
} finally {
    Pop-Location
}
