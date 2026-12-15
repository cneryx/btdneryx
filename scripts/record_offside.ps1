param(
    [int]$Seconds = 30,
    [string]$OutFile = "calibration\offside_btdb_60fps.mp4"
)

$dir = Split-Path -Parent $OutFile
if ($dir) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }

$proc = Get-Process -Name "Battles-Win" -ErrorAction SilentlyContinue
if (-not $proc) {
    Write-Error "Bloons TD Battles (Battles-Win.exe) is not running. Launch it first."
    exit 1
}

Write-Host "Recording 'Bloons TD Battles' window at 60fps for $Seconds seconds -> $OutFile"
Write-Host "Press 'q' in this terminal early to stop and finalize the MP4 cleanly."

ffmpeg -y -f gdigrab -framerate 60 -i "title=Bloons TD Battles" -t $Seconds -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p "$OutFile"
