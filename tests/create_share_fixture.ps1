# Original synthetic speech for a real upload/transcribe/render tunnel check.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$fixtureDir = Join-Path (Get-Location) 'outputs\share-test'
New-Item -ItemType Directory -Force -Path $fixtureDir | Out-Null
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speaker.Rate = -1
    $speaker.SetOutputToWaveFile((Join-Path $fixtureDir 'story.wav'))
    $speaker.Speak('Last spring, I tried growing basil on my kitchen windowsill. At first, I watered the plant every morning because I thought more water meant faster growth. Within a week, the leaves began turning yellow. I checked the pot and discovered that the water had nowhere to go. The roots were sitting in wet soil all day. I moved the basil into a container with drainage holes and placed a small tray underneath it. Then I changed one simple habit. Instead of watering on a fixed schedule, I touched the top of the soil first. If it still felt damp, I waited. I also moved the pot closer to a sunny window. After two weeks, new green leaves appeared. The important lesson was that healthy plants need a balance of light, water, and air around their roots. Start with a small pot, make sure excess water can drain, and watch the plant before deciding what it needs. A few minutes of attention can make gardening much easier.')
} finally {
    $speaker.Dispose()
}
& '.\.venv\Scripts\python.exe' -c "import subprocess; from local_runtime import executable; subprocess.run([executable('ffmpeg'), '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=0x334155:s=640x360:r=25', '-i', 'outputs/share-test/story.wav', '-shortest', '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac', 'outputs/share-test/story.mp4'], check=True)"
exit $LASTEXITCODE
