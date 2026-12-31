# Original text spoken by a local Windows voice; no third-party video/downloads.
$ErrorActionPreference = 'Stop'
$fixtureDir = Join-Path (Split-Path $PSScriptRoot -Parent) 'outputs\transcription-test'
New-Item -ItemType Directory -Force -Path $fixtureDir | Out-Null
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speaker.SetOutputToWaveFile((Join-Path $fixtureDir 'speech.wav'))
    $prompt = New-Object System.Speech.Synthesis.PromptBuilder
    $prompt.AppendText('This is an offline transcription test. Every word should have a timestamp.')
    $prompt.AppendBreak([TimeSpan]::FromSeconds(4))
    $prompt.AppendText('After the silence, the timestamps should still match the original video.')
    $speaker.Speak($prompt)
} finally {
    $speaker.Dispose()
}
Write-Host "Created original spoken test audio in $fixtureDir"

