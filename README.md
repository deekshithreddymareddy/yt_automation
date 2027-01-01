# Local Shorts

[![tests](https://github.com/deekshithreddymareddy/yt_automation/actions/workflows/tests.yml/badge.svg)](https://github.com/deekshithreddymareddy/yt_automation/actions/workflows/tests.yml)

An AI video studio that runs on one Windows PC. Type a topic and it researches the story, writes the script, records the
voice, finds real photographs and film, edits the video, makes the thumbnails and the upload text, and then checks its own
work and says whether the video is ready to post.

It makes two kinds of video for YouTube: **Shorts** (under a minute) and **long videos** (10 to 20 minutes, mostly true
stories: mysteries, history, true crime). It can also cut a long video you already have into Shorts, and it has an SEO
tool for titles, tags and descriptions.

Everything except the writing runs on the PC itself: speech, pictures, film search, editing and every check. The website
opens only on the computer it runs on (`127.0.0.1`).

## What is in it

| Part | What it does |
| --- | --- |
| **Long videos** | From a topic to a finished 10-20 minute video with chapters, subtitles, music, three thumbnails and the upload text. |
| **Shorts** | 1 to 3 new Shorts from a topic, or clips cut from a long video (a YouTube link or a file). |
| **SEO Studio** | Keyword research, titles, tags, descriptions and a score that explains itself. |
| **History** | Every finished video, with what it cost, how much of it is real pictures, and what to check before posting. |
| **Its own checks** | Facts against the source, a safety check for true stories, how natural the script sounds, the edit (pace, pictures, sound), and an estimate of how well the video can do. A video that fails is shown as not ready. |

## What it looks like

| Long videos: type a topic | History: every finished video |
| --- | --- |
| ![The Long videos page with the topic box](docs/screenshots/long.png) | ![The History page with finished long videos](docs/screenshots/history.png) |

| Shorts | SEO Studio |
| --- | --- |
| ![The Shorts page](docs/screenshots/shorts.png) | ![SEO Studio: keyword research](docs/screenshots/seo.png) |

## How a long video is made

```mermaid
flowchart TD
    A[Topic or short prompt] --> B[Find the Wikipedia article<br/>safety rules for true stories]
    B --> C[Plan and script<br/>Claude Opus writes, Claude Fable judges]
    C --> D[Free checks on this PC<br/>facts, honesty, natural speech]
    D --> E[Voice<br/>Chatterbox or Kokoro, heard back with Whisper]
    E --> F[Pictures for every sentence<br/>archive photos, old film, stock, painted fill]
    F --> G[Cut plan<br/>pace, camera moves, captions, cards, maps]
    G --> H[Render<br/>FFmpeg on the graphics card, music and sound]
    H --> I[Check the finished file<br/>edit rules, share of real pictures, view potential]
    I --> J[Thumbnails, title, description, chapters]
    J --> K{Ready to post?}
    K -- yes --> L[Shown as Ready]
    K -- no --> M[Shown with what to put right]
```

The long sections below describe each step, with the dates they were built and what was measured.
[docs/MODULES.md](docs/MODULES.md) is a map of the code: which file to open for what.
[SECURITY.md](SECURITY.md) says what leaves the computer, how the keys and the website are protected, and what the app does not try to do.

## Built with

| Area | Technology |
| --- | --- |
| Language and web | Python 3.11, FastAPI, Uvicorn, Pydantic; the pages are plain HTML, CSS and JavaScript with no framework |
| Writing and judging | Anthropic API: Claude Opus 5.6 writes, Claude Fable 5.2 judges; prompt caching and a hard cost limit per video |
| Local language model | Ollama, for choosing highlights without any paid service |
| Speech to text | faster-whisper (CTranslate2) for transcripts and word times |
| Text to speech | Chatterbox and Kokoro (ONNX), both on this PC |
| Pictures | SDXL (RealVisXL Lightning) through PyTorch for painted scenes, Real-ESRGAN to enlarge small photos, OpenCV and Pillow |
| Real material | Wikimedia Commons, Library of Congress, NASA, the Met Museum, Openverse and the Internet Archive for photos and old film; Pexels, Pixabay and Coverr for stock video |
| The host | Wan 2.2 image-to-video for a filmed presenter, made once and reused |
| Editing | FFmpeg with NVENC (NVIDIA), own cut planner, captions, title cards, maps, music and sound effects |
| Research | Wikipedia and Wikimedia page views, YouTube Data API |
| Storage | SQLite for SEO Studio, JSON files for runs |
| Tests | Over 3,700 unit and integration tests (`unittest`), run offline without the graphics card |

Hardware it was built on: a laptop with an RTX 5050 (8 GB) and 24 GB of memory.

## Known limits (1 January 2027)

- A 10-minute told story takes 20 to 70 minutes on this laptop and costs up to 4 US dollars in Claude calls (the limit is in the code).
- It needs an NVIDIA graphics card with 8 GB for the pictures, the voice and the rendering.
- Picture choice and pace are still being improved. The app's own checks find such faults, and a video with faults is shown as not ready.
- True stories need a Wikipedia article: the facts are checked against it.
- One video is made at a time, for one user. There are no accounts.

## Quick start

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1     # Python environment, FFmpeg, libraries
.\.venv\Scripts\python.exe download_models.py            # models, once
copy .env.example .env                                   # then put in your own keys
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

Then open http://127.0.0.1:8000. Sections 1 to 4 below explain every step, and [The website](#the-website-31-december-2026)
explains the pages.

## Running the tests

```powershell
.\.venv\Scripts\python.exe scripts\run_tests.py                  # every file, four at a time, about 11 minutes
.\.venv\Scripts\python.exe scripts\run_tests.py seo potential    # only the files with these words in their name
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_potential.py"   # one file, with its full output
```

The tests use stand-ins for Claude, the network and the graphics card, so they cost nothing and run offline. Each file's
output is kept in `outputs/testlogs`.

On every push GitHub runs the test files that need no models, no graphics card and no FFmpeg (`tests/ci.txt`: more than a
hundred files, about 2,900 tests) on a clean Windows machine: `.github/workflows/tests.yml`. A second job installs FFmpeg and runs the files that need it
and nothing else (`tests/ci-ffmpeg.txt`: captions, cuts, sound and the renders of Shorts). The same run checks every Python file for names
that are used but never made, or made but never used (`ruff check .`, set up in `ruff.toml`).

How much of the code those tests run is measured there too (`.github/workflows/coverage.yml`, `.coveragerc`). On
1 January 2027 it was 87% of the 52,852 statements of the app. What they do not reach is mainly the code around the model
files, the graphics card and the network (painting, Whisper, downloads); the tests that need the models cover part of
that on the PC. The table by file is on the summary page of each Coverage run.

## How this guide is ordered

The project grew in stages, and the guide kept the order it was built in: first cutting Shorts out of a long video (stages 1
to 6), then the AI editor, Autopilot, the presenter look, long videos and the website. Each section carries its date.
[CHANGELOG.md](CHANGELOG.md) lists what was built when, newest first.

**SEO Studio:** keyword research, title and tag generation, complete metadata packages, live explainable scoring, saved
projects and exports. See [setup, API, scoring and limitations](docs/SEO_STUDIO.md) and the optional
[.env configuration template](.env.example).

**Cutting Shorts from a video (stages 1-6):** stage 1 is installation and an offline hardware and model test. The download
step accepts a YouTube link and caches the video. Stage 2 transcribes into segment and word timestamps. Stage 3 selects
highlights with local Ollama; stage 4 renders vertical, captioned clips. Stage 5 connects these steps into one resumable
command. Stage 6 is the local website with a serial job queue, progress and playable results.

**AI editor:** with an Anthropic API key in `.env`, Claude chooses the moments,
reviews them and writes titles, descriptions and hashtags, in parallel. Without
a key the local Ollama model is used as before. See
[Claude AI editor and faster rendering](#claude-ai-editor-and-faster-rendering-december-2026).

**Find a video:** type a niche and the app shows what is trending this week and
which video you may reuse should make the best shorts, then makes them in one
click. See [Find a video automatically](#find-a-video-automatically-december-2026).

**Autopilot:** type a niche and click once. The app finds what is trending,
writes original scripts, records a natural voice, edits each short with
captions, music and sound effects, writes the SEO, and tells you when it is
ready to post. About 40 seconds and $0.04 per short. See
[Autopilot](#autopilot-from-a-niche-to-shorts-ready-to-post-december-2026).

**Long videos:** the same one click makes a 10, 15 or 20 minute video with
chapters, title cards, on-screen headlines and key points, subtitles, music, a
thumbnail and chapter timestamps in the description. The simple look takes about 5 minutes
and $0.40 for a 10-minute video; a told story with real pictures takes 20 to 70 minutes and up to $4. See [Long videos](#long-videos-10-20-minutes-in-one-click-december-2026).

Project source is MIT licensed (see `LICENSE`); dependencies and model weights
retain their respective upstream licenses. The application and selected
libraries/models can be used without paid APIs (Ollama mode). In Claude mode,
transcript text (never the video or audio) is sent to the Anthropic API.
Windows, NVIDIA's driver, CUDA, cuDNN, and NVENC's driver components are not an
entirely open-source platform. NVIDIA acceleration requires those proprietary
components. Internet is needed to install software, download weights, and
fetch each new YouTube video. Cached videos and local files can be transcribed
offline. Transcription and rendering always run locally; in Ollama mode all
model inference also stays on localhost.

## What is not in this repository

GitHub holds the code, the tests, the guides and the small pictures and voices the app needs. These stay on the PC:

| Left out | How to get it |
| --- | --- |
| `.env` (your API keys) | Copy `.env.example` to `.env` and put in your own keys. Never upload this file. |
| `models/`, `.venv/`, `.tools/` | `setup.ps1` and `download_models.py` (sections 1 and 3). |
| `assets/generated/` | `python sounds.py` makes these sounds. |
| `assets/music_bank/`, `assets/film_library/`, `assets/sfx/real/`, `assets/photo_library/` | `tools/music_bank_build.py`, `tools/film_library_build.py`, `tools/sound_library_build.py`, `tools/photo_library_build.py`. |
| `assets/map/` | Free map data from Natural Earth (naturalearthdata.com): the 1:10m countries, land borders and shaded relief files. |
| `outputs/`, `downloads/` | Your own videos. |

## 1. Install into this project

Run in a normal **PowerShell** terminal (no administrator or global Python
change required). Allow roughly 20 GB free for tools, packages, caches, and
weights, plus additional space for your own videos and outputs.

```powershell
Set-Location -LiteralPath 'C:\path\to\yt_shorts'
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

`ExecutionPolicy Bypass` applies to this child PowerShell process only. Setup:

1. Downloads the open-source `uv` executable under `.tools`.
2. Installs a managed Python 3.11 into `.tools/python` and creates `.venv`.
3. Installs **PyTorch 2.9.1 from the cu128 index**, faster-whisper 1.2.1,
   and CTranslate2 4.9.1. Records all resolved Python versions in
   `requirements-resolved.txt`.
4. Downloads Gyan's FFmpeg essentials ZIP, verifies its published SHA256, and
   extracts it under `.tools/ffmpeg`. No global PATH changes.
5. Installs `yt-dlp[default]` (including YouTube JS solver scripts) into `.venv`
   and the Deno runtime under `.tools/deno` for YouTube extraction.
6. Installs `opencv-python-headless`, including its offline Haar face detector,
   for the renderer. No additional face model download is needed.
7. Installs FastAPI/Uvicorn and python-multipart for the local website, plus HTTPX for API tests.

The latest uv/FFmpeg/Deno and Python 3.11 patch are resolved at setup time; those
bootstrap downloads are not a fully reproducible lock. The report records the
actual Python/FFmpeg versions. Keep the project tools and resolved package list
for reproducibility. Rerunning setup reuses installed local tools.

The substantive package commands executed by the script are:

```powershell
.\.tools\uv\uv.exe pip install --python .\.venv\Scripts\python.exe torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\.tools\uv\uv.exe pip install --python .\.venv\Scripts\python.exe -r .\requirements-setup.txt
.\.tools\uv\uv.exe pip check --python .\.venv\Scripts\python.exe
```

The Windows Torch wheel supplies CUDA 12.8/cuBLAS/cuDNN DLLs; `local_runtime.py`
adds that directory to this process's DLL search path before CTranslate2 loads.
A separate CUDA toolkit installation is unnecessary for these prebuilt wheels.
Torch and CTranslate2 contain different GPU kernels: passing a Torch check
does **not** prove faster-whisper compatibility. The full test runs both.
The CUDA version in `nvidia-smi` indicates driver support, not the installed
Python wheel's CUDA runtime.

## 2. Start local Ollama

Ollama is already installed on this PC. On another PC, install using the
[official Windows download](https://ollama.com/download/windows), then reopen
PowerShell. If its tray application/server is running, quit it before starting
the project server so the settings below actually take effect.

In a **second PowerShell terminal**:

```powershell
Set-Location -LiteralPath 'C:\path\to\yt_shorts'
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_ollama.ps1
```

Leave this terminal running. The server binds to `127.0.0.1:11434`, disables
cloud features, stores weights under `models/ollama`, permits one concurrent
request and one loaded model, and defaults to immediate model unloading.
This does not alter your existing user model directory or persistent settings.
Use Ctrl+C in that terminal to stop it. Do not run other GPU jobs during tests.

## 3. Download models once

Back in the first terminal, while internet access is available:

```powershell
.\.venv\Scripts\python.exe .\download_models.py
$env:OLLAMA_HOST = '127.0.0.1:11434'
ollama pull qwen2.5:7b
ollama list
```

Expected: `models/faster-whisper-large-v3/model.bin` and a download manifest
with the resolved Hugging Face revision; `ollama list` includes `qwen2.5:7b`.
The downloads total several GB. Failed downloads can be retried with the same
commands. They do not upload or inspect your media.

## 4. Run the offline setup test

Keep the local Ollama server running. Disconnect from the internet if you want
to prove offline operation. Run:

```powershell
.\.venv\Scripts\python.exe .\gpu_test.py
$LASTEXITCODE
```

Expected checks:

```text
[PASS] Python 3.11: ...
[PASS] NVIDIA driver: NVIDIA GeForce RTX 5050 Laptop GPU, ...
[PASS] Ollama idle: ...
[ENCODER] Using libx264
[PASS] FFmpeg H.264 + captions + audio: ...
[PASS] Torch CUDA + cuDNN: ...
[PASS] faster-whisper large-v3: ...
[PASS] Ollama qwen2.5:7b: ...
Report: ...\outputs\setup\gpu_report.json
STAGE 1 PASSED
0
```

Open `outputs/setup/nvenc_test.mp4`: it should be a two-second 1080×1920 test
pattern with **LOCAL GPU TEST** burned in and an audible tone. `config.py` sets
`VIDEO_ENCODER = 'auto'`: try `h264_nvenc` first, then retry with CPU `libx264`
using `-preset ultrafast -crf 21` if NVENC fails. The console and JSON report
identify the actual encoder and preserve the NVENC failure reason. Either
encoder can pass the test. The legacy filename `nvenc_test.mp4` is retained;
the report's `encoder` field is authoritative. The test also decodes the result
and checks its video/audio streams. This validates the
`loudnorm` filter runs, not the loudness quality of a real production clip.

Set `VIDEO_ENCODER = 'h264_nvenc'` or `'libx264'` to force an encoder without
fallback. `encoding.py` holds the shared policy for this test and future render
code. This setting affects video encoding only; transcription still uses CUDA.

The report includes timings, package versions, CUDA/cuDNN versions, GPU name,
and failures. Synthetic silence exercises the actual large-v3 encoder/decoder
and word-timestamp path, but does not measure transcription accuracy. No
third-party footage is used. For a real-world transcription accuracy check,
use a short recording you own or have permission to process.

Torch and Whisper run in separate, sequential child processes. Each exits
before the next GPU step, releasing its CUDA allocations. Ollama runs last,
requests `keep_alive: 0`, and verifies its model is unloaded. Its smoke test
proves local JSON generation; it does not assert that all layers were on GPU.
The later highlight stage will record offload and actual task timings.

For a smaller check after installation, before downloading weights:

```powershell
.\.venv\Scripts\python.exe .\gpu_test.py --quick
```

This still requires an idle local Ollama server, writes `gpu_report_quick.json`,
and tests CUDA/FFmpeg without model inference. It cannot mark stage 1 complete.

## Troubleshooting

| Error | Meaning / action |
|---|---|
| Python 3.13 detected | Use `.\.venv\Scripts\python.exe`, not `python` or `py`. |
| Cannot resolve pypi.org / download host | Setup needs network access. Retry from a normal network-enabled PowerShell. |
| Port 11434 already in use | Quit the existing Ollama tray app/server, then run `start_ollama.ps1` again. |
| Ollama has resident models | Run `ollama ps`, then `ollama stop MODEL_NAME` for each listed model; retry. |
| Missing large-v3 or Qwen | Run the model download commands while online, with the project Ollama server running. |
| Missing `cublas64_12.dll` / `cudnn64_9.dll` | Rerun setup; use the project Python and cu128 Torch wheel. Do not copy random DLLs into System32. |
| `VCRUNTIME140` / `MSVCP140` missing | Install Microsoft's [x64 Visual C++ redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe); reopen PowerShell. |
| `no kernel image` / `invalid device function` | The failing backend lacks usable Blackwell kernels. Share the report; do not downgrade to CUDA 11/12.6. Torch passing does not fix CTranslate2. |
| CUDA out of memory | Close other GPU workloads; stop resident Ollama models. The Whisper test uses `int8_float16`, one worker, no batching. |
| NVENC API `Required 13.1 Found 13.0` | This FFmpeg build requires a newer NVENC driver API than driver 592.82 provides. Auto mode uses CPU libx264. CUDA transcription can still pass. |
| Both encoders fail | Inspect both errors in the report; common causes include invalid input/filter options, permissions, or a full disk. |

CTranslate2 large-v3 passed on this PC, so stage 2 uses faster-whisper. An
openai-whisper/whisper.cpp fallback has not been needed or provisioned; no
backend/model is silently downloaded if transcription fails.

Paste the failing console output or the report contents for diagnosis.

## Download a YouTube video, then transcribe

Use a video you own or have permission to process. In the project folder:

```powershell
.\.venv\Scripts\python.exe .\transcribe.py 'https://www.youtube.com/live/izXcd-bU72k?si=OJYJRrpeKn8U8tP2'
```

For this ID, expected files are `downloads/izXcd-bU72k.mp4` and
`outputs/izXcd-bU72k/transcript.json`. The console shows:

```text
[DOWNLOAD] Downloading izXcd-bU72k (best available up to 1080p)...
... yt-dlp download and FFmpeg merge progress ...
[DOWNLOAD] Saved: ...\downloads\izXcd-bU72k.mp4
[TRANSCRIBE] Decoding audio locally...
... transcription progress ...
[TRANSCRIBE] Saved: ...\outputs\izXcd-bU72k\transcript.json
[TRANSCRIBE] Worker exited; CUDA allocations released.
```

`download.py` uses the best video stream with height at most 1080 pixels and
the best audio, or a combined stream if separate streams are unavailable.
Local FFmpeg merges/remuxes to MP4 without re-encoding, so downloading does
not depend on NVENC and does not allocate model VRAM. MP4 video may be AV1,
VP9, or H.264 depending on the best available source; the later rendering
stage will produce H.264 clips.

Completed downloads are named by video ID. A cached file prints
`[DOWNLOAD] Already exists; skipping download: ...` without contacting YouTube.
Interrupted transfers stay under `downloads/.partial/<id>/`; retry the same
command to resume them. A final cache file is published only after FFmpeg
finishes and the audio/video streams and height limit are verified. Leave
space for both input streams and the merged MP4 during downloading.

Supported links include `watch?v=`, `youtu.be/`, `/shorts/`, `/live/` archives,
and `/embed/`. Tracking parameters and playlist parameters are discarded; only
the named video is downloaded. Currently active/upcoming broadcasts are
rejected because this step needs a finite recording.

To download without starting transcription:

```powershell
.\.venv\Scripts\python.exe .\download.py 'https://www.youtube.com/watch?v=izXcd-bU72k'
```

If YouTube asks you to sign in to confirm you're not a bot, authenticate with
one of these options:

```powershell
.\.venv\Scripts\python.exe .\download.py 'https://www.youtube.com/watch?v=izXcd-bU72k' --cookies-from-browser firefox
.\.venv\Scripts\python.exe .\download.py 'https://www.youtube.com/watch?v=izXcd-bU72k' --cookies-file 'C:\path\to\cookies.txt'
```

Use `chrome` or `edge` instead of `firefox` when appropriate. A cookie file
must be exported in Netscape format. yt-dlp reads browser cookies or the file
directly; this project does not copy cookie data into project files or logs.
You can also download the video in your browser and use the local file instead.

To retranscribe a cached video, add `--force` to the `transcribe.py` command.
This replaces only the transcript after success and reuses the downloaded MP4.
Local-file input continues to work. New links need internet access; no cloud
transcription or paid API is used.

For an existing installation, rerun `setup.ps1` to add yt-dlp/Deno. If YouTube
changes break extraction later, update the downloader and its solver together:

```powershell
.\.tools\uv\uv.exe pip install --python .\.venv\Scripts\python.exe --cache-dir .\.tools\uv-cache --upgrade 'yt-dlp[default]'
```

Private, removed, age-restricted, or otherwise unavailable videos may still
fail. See [yt-dlp's YouTube runtime requirements](https://github.com/yt-dlp/yt-dlp/wiki/EJS).

## Stage 2: transcribe a local video

Use a recording you own or have permission to process. No extra downloads or
packages are required after setup. Ollama may be stopped; if it is running,
it must have no resident models. Stop other GPU jobs before transcription.

```powershell
.\.venv\Scripts\python.exe .\transcribe.py 'C:\path\to\my-video.mp4' --language en --output '.\outputs\my-video\transcript.json'
```

Omit `--language` to detect it, or use another supported code (for example,
`te` for Telugu). Without `--output`, the destination is
`outputs/<input filename without extension>/transcript.json`. Existing files
are preserved unless you pass `--force`.

Expected final messages:

```text
[TRANSCRIBE] ... segments, ... words; ...s elapsed.
[TRANSCRIBE] Saved: ...\transcript.json
[TRANSCRIBE] Worker exited; CUDA allocations released.
```

The JSON contains `text`, `language`, `duration`, `duration_after_vad`, model
and run metadata, plus `segments`. Each segment has `id`, `start`, `end`,
`text`, confidence fields, and a `words` array containing `start`, `end`,
`word`, and `probability`. Times are seconds on the **original decoded audio
timeline**, including gaps removed during VAD. Word strings retain spaces and
punctuation. A top-level `words` array also lists every word in order, with
`word`, `start`, and `end`. No-speech inputs produce valid JSON with empty
segments/words.

`transcribe.py` defaults to local large-v3, CUDA `int8_float16`, one worker,
`BatchedInferencePipeline` with batch size 8 and beam size 1. Allocation failures
retry with batches 4, 2, then 1; partial results are discarded before retrying.
`--batch-size 1` through `8` allows an explicit lower memory budget. It retains
`word_timestamps=True`, `vad_filter=True`, a 500 ms silence threshold, and
`condition_on_previous_text=False`. It fully consumes faster-whisper's lazy
iterator. VAD's model is bundled with faster-whisper; inference is offline.
Audio is decoded to mono 16 kHz in memory; very long recordings need memory
proportional to their audio duration (about 230 MB/hour for the decoded array,
plus model/features/intermediate arrays).

For later pipeline integration, import `transcribe_video` from `transcribe`.
It launches a child process and waits for it to exit before publishing JSON.
The parent never imports Torch/Whisper. This releases CTranslate2's CUDA
allocations even after worker failure, without relying on Torch's
`empty_cache()`. A temporary file is atomically renamed only after success;
failed/cancelled jobs do not replace a prior successful transcript.

Run the regression tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Reproduce the synthetic speech/video integration test:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tests\create_speech_fixture.ps1
.\.venv\Scripts\python.exe .\tests\smoke_transcription.py
```

This uses original text with an installed Windows speech voice solely to
create test media; it is not a dependency of the application. It tests an
actual MP4 input, word timestamps across a four-second silence, VAD removal,
silent input, and failure on a video without audio while preserving a previous
transcript. Expected: `STAGE 2 SYNTHETIC TEST PASSED`. Artifacts and measured
results are under `outputs/transcription-test/`, including `test_report.json`.
Synthetic speech validates operation, not podcast/lecture accuracy.

Upstream references: [faster-whisper word timestamps and VAD](https://github.com/SYSTRAN/faster-whisper#word-level-timestamps),
[FFmpeg libx264 options](https://ffmpeg.org/ffmpeg-codecs.html#libx264_002c-libx264rgb).

## Stage 3: select highlights

Keep the project Ollama server running (`start_ollama.ps1`) with the local
`qwen2.5:7b` model already downloaded. Let transcription finish before starting
highlight selection. From the project folder:

```powershell
.\.venv\Scripts\python.exe .\highlights.py Xg2C5Q10dQo --top 5 --model qwen2.5:7b --min-score 8
```

This reads `outputs/Xg2C5Q10dQo/transcript.json` and writes
`outputs/Xg2C5Q10dQo/clips.json`. An explicit transcript path also works:

```powershell
.\.venv\Scripts\python.exe .\highlights.py '.\outputs\Xg2C5Q10dQo\transcript.json' --top 5
```

Expected console output (counts depend on the transcript/model response):

```text
[HIGHLIGHTS] 38 segments; 9 window(s); 240s windows / 30s overlap; model=qwen2.5:7b.
[HIGHLIGHTS] Pass 1 window 1/9: 0.0-240.0s...
... proposal counts for each window ...
[HIGHLIGHTS] Pass 2 candidate 1/N: ...
[HIGHLIGHTS] Pass 2 candidate 1/N: total=...
[HIGHLIGHTS] Found N clip(s); ... proposals; ... unique cuts scored.
[HIGHLIGHTS] Saved: ...\outputs\Xg2C5Q10dQo\clips.json
[HIGHLIGHTS] Audit: ...\outputs\Xg2C5Q10dQo\candidates.json
```

`clips.json` is a JSON array sorted by descending score. Every item contains
`start`, `end`, `title`, `scores`, `total` (1–10), and `reason`. The legacy
`score` key remains as an alias of `total`. `scores` contains `hook`,
`standalone`, `emotion`, and `ending`, each on a 1–10 scale. Times are absolute
seconds on the source timeline. The existing CLI, `find_highlights(..., top=...)`,
pipeline, renderer, and website remain compatible. No video is rendered here.

The selector uses **240-second windows with 30 seconds of overlap** (starts
0, 210, 420, ...). Whole crossing segments provide context; proposed and snapped
clips must stay inside their window. Empty windows and redundant trailing
windows are omitted. Pass 1 proposes up to six 30–60 second cuts per window.
Pass 2 sees **only the cut's spoken text**, without the proposal's title, reason,
or surrounding context, and independently scores its hook, standalone meaning,
emotion/surprise, and finished ending. Both prompts prefer complete stories,
surprising facts, strong opinions, and clear answers, starting at a new idea.

All requests use JSON mode, temperature **0.2**, seed 42, an 8192-token context,
and `keep_alive: 0`. Calls run sequentially, with explicit unloading and a check
of `/api/ps` before continuing. `--model` selects an already-installed local
Ollama model (default `qwen2.5:7b`). The selector never downloads models itself.

Each proposed start snaps to the nearest original segment start; each end
snaps to the nearest original segment end. Ties use the earlier start/later
end. Only resulting durations of 20–90 seconds survive. Identical snapped cuts
are scored once; all remaining overlaps are resolved in favor of the higher
score. Adjacent endpoints are allowed. Segment boundaries are not guaranteed
to be grammatical sentence boundaries; the critic rejects unfinished thoughts.

**Scoring:** the four model scores have equal weight, and Python recomputes their
mean rather than trusting model arithmetic. Small bonuses are then added:
`0.25 × min(words_per_second / 3, 1)`, `0.15` for a question mark, and `0.10`
for a decimal digit (including Unicode digits). The total is capped at 10.
Pace includes pauses in the clip duration; word timestamps supply the clipped
text, with complete segment text as a fallback for older transcripts. Question
and number signals are deliberately simple; they do not recognize every spoken
question or spelled-out number. All weights and quality gates are together in
`SCORING_CONFIG` near the top of `highlights.py`.

`--min-score` defaults to **8** and accepts 1–10. If fewer than `--top` (default 5)
non-overlapping clips reach it, the selector warns and fills available slots
with the best lower-scoring eligible clips. It never backfills malformed cuts,
filler starts, a critic's explicit rejection, or standalone/ending scores below
4. Consequently the output can contain fewer than `--top`, including zero.
English starts `so`, `um`, and `and` also have a deterministic rejection check;
the model judges filler and completeness in other languages.

Malformed JSON, missing fields, invalid scores/times, and truncated model
responses trigger **one retry** for that window or candidate. A second failure
warns and skips just that item. No `eval` or guessed JSON repair is used.
A short non-empty transcript is still sent to Ollama;
if it cannot produce a valid clip, the script prints `Found 0 clip(s)` and
writes `[]`. Empty transcripts also produce `[]` without loading the model.
Unusually long source segments can prevent otherwise promising clips from
surviving the duration filter; timestamps are never fabricated to fill gaps.

`candidates.json` includes all proposals, selected/rejected status, rejection
reasons, fallback flags, duplicate references, clip text, four scores, computed
total, model-reported total, cheap signals, generation failures, and run settings
(including model digest when available). Candidates rejected before scoring have
`scores: null` and `total: null`; scores are never invented. Exact duplicates reuse
their original candidate's scores. This audit lets you see what was discarded.

Successful runs atomically replace each JSON file. An unavailable server, missing
model, or failed unloading check stops the run before either previous output is
replaced. No new Python dependencies or online services are required.

### Rate and compare highlight selection

After each selection run, rate it **before running selection again**:

```powershell
.\.venv\Scripts\python.exe .\evaluate.py Xg2C5Q10dQo
```

The terminal lists each selected clip's title, time range, total, and full spoken
text, then asks `Your rating (1-5, q to cancel):`. After all ratings, it prints
`[EVALUATE] Average: .../5 across N clips.` and appends one comparison row to
the project's `ratings.csv`. The row preserves the model name, all selection
settings, average, individual ratings, and hashes identifying the exact input
and selection. Existing rows are retained. `q`, Ctrl+C, or end-of-input cancels
without adding a partial row. An empty selection adds no row. Use
`--ratings .\outputs\my-ratings.csv` for a different destination.

For another model, substitute an installed name shown by `ollama list` in the
same `highlights.py ... --model NAME --min-score 8` command, then run `evaluate.py`
again. Use the same videos/settings and rating criteria for comparisons. For a
threshold comparison with the default model:

```powershell
.\.venv\Scripts\python.exe .\highlights.py Xg2C5Q10dQo --top 5 --model qwen2.5:7b --min-score 7.5
.\.venv\Scripts\python.exe .\evaluate.py Xg2C5Q10dQo
```

Evaluation measures your judgment of **transcript selection**, not crop, audio,
or caption quality. It checks that `clips.json` and the transcript match the
audit, preventing accidental attribution of old clips to a different model.

Run Stage 3's regression tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_highlights.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_evaluate.py -v
```

API reference: [Ollama generate options, JSON output and keep_alive](https://docs.ollama.com/api/generate).

## Stage 4: render the clips

From the project folder:

```powershell
.\.venv\Scripts\python.exe .\render.py Xg2C5Q10dQo
```

This reads `outputs/Xg2C5Q10dQo/clips.json` and `transcript.json`. It finds the
source video using the transcript's `source` path, with
`downloads/Xg2C5Q10dQo.mp4` as a fallback. Results are numbered in the order of
the clips array: `clip1.mp4`, `clip2.mp4`, etc. in the same output folder.

Expected output for the current one-clip selection:

```text
[RENDER] 1 clip(s) from Xg2C5Q10dQo.mp4.
[RENDER] Clip 1/1: 160.69-187.46s; finding face...
[RENDER] median_face crop; faces in 3/8 frames; 7 caption groups. Encoding...
[ENCODER] h264_nvenc failed; retrying libx264 (ultrafast, CRF 21).
... NVENC diagnostic ...
[ENCODER] Using libx264
[RENDER] Saved: ...\outputs\Xg2C5Q10dQo\clip1.mp4
[RENDER] Done: 1 clip(s), 1080x1920, captions + normalized audio.
```

For explicit file paths:

```powershell
.\.venv\Scripts\python.exe .\render.py 'C:\path\to\my-video.mp4' --clips '.\outputs\my-video\clips.json' --transcript '.\outputs\my-video\transcript.json'
```

The renderer uses local FFmpeg to sample up to 8 frames from each selected
range. OpenCV's bundled Haar classifier detects faces on CPU; it takes the
largest face in each frame and uses the median position for one stable 9:16
crop. When no face is detected it uses the center. This is a prominent-face
heuristic, not active-speaker recognition; scene cuts, movement, profiles,
occlusion, and multiple speakers can need later tracking improvements.

FFmpeg handles AV1 decoding and source rotation, and the sampler and final
renderer share the same square-pixel normalization. Crops are scaled to
1080×1920 at 30 fps. Captions use groups of up to three word entries, clamped
to the selected interval and shifted to clip-relative time. Groups break at
long silent gaps. Bold 80-pixel text has a black outline/shadow; its lower
edge sits above the bottom 20% of the frame. The installed Windows Nirmala UI
font supports Telugu, Hindi and Latin. Transcript braces/backslashes cannot inject
ASS formatting commands. Caption timing follows the saved transcript; rendering
does not correct inaccurate words or unusually long word timestamps.

Audio is trimmed to the selected interval and normalized with a measured
two-pass `loudnorm` filter (target -16 LUFS, -1.5 dBTP, LRA 11), then encoded
as stereo AAC at 48 kHz. Silent/unmeasurable audio uses the standard filter
without invalid infinite measurements. The existing `VIDEO_ENCODER` policy
is reused: auto tries NVENC then libx264 `ultrafast`, CRF 21. Two CPU clip jobs
run concurrently, with four encoder threads per job. SFX planning, when enabled,
uses local Ollama before rendering and confirms unloading after generation.

Each MP4 is probed for H.264/AAC, dimensions and duration, and fully decoded
to check for corruption before replacing its numbered output. Intermediate
frames are temporary. The renderer also saves `clip1.ass` etc. for caption
inspection and `render_report.json` with crop, face count, encoder and loudness
details. Rerunning replaces outputs for the current selected clips after each
successful encode. An empty clips array reports zero rendered videos.

Open the resulting MP4 and check the face framing, caption legibility and
timing, and audio. Run the Stage 4 tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_render.py -v
```

For an older environment missing OpenCV, rerun setup or install just that
dependency:

```powershell
.\.tools\uv\uv.exe pip install --python .\.venv\Scripts\python.exe --cache-dir .\.tools\uv-cache 'opencv-python-headless>=4.10,<5'
```

References: [OpenCV face detection](https://docs.opencv.org/4.x/d1/de5/classcv_1_1CascadeClassifier.html),
[FFmpeg loudnorm](https://ffmpeg.org/ffmpeg-filters.html#loudnorm).

## Stage 5: run the pipeline

Keep the project Ollama server running in its own terminal. Then run:

```powershell
.\.venv\Scripts\python.exe .\pipeline.py 'https://www.youtube.com/watch?v=PHSsdHu2Er0' --top 5
```

The same command accepts a local video file path in place of the YouTube link:

```powershell
.\.venv\Scripts\python.exe .\pipeline.py 'C:\path\to\my-video.mp4' --top 5
```

Speech is transcribed as English (`--language en` is the default).

The pipeline downloads the video (or reuses the cache), transcribes it (or
reuses a valid existing transcript), selects highlights, and renders all
selected clips. Highlight selection and rendering run again each time they
are selected. Final clip paths and measured stage timings are printed:

```text
[PIPELINE] Starting download...
[PIPELINE] download: cached (...s)
[PIPELINE] Starting transcribe...
[PIPELINE] transcribe: cached (...s)
[PIPELINE] Starting highlights...
... highlight progress ...
[PIPELINE] Starting render...
... rendering progress ...
[PIPELINE] Completed.
[PIPELINE] Stage timings:
  download: ...s (cached)
  transcribe: ...s (cached)
  highlights: ...s (completed)
  render: ...s (completed)
[PIPELINE] Total: ...s
[PIPELINE] Final clips: N
  ...\outputs\PHSsdHu2Er0\clip1.mp4
[PIPELINE] Report: ...\outputs\PHSsdHu2Er0\pipeline_report.json
```

Add `--force` to rebuild the transcript, then select and render again. The
download cache is retained. `--language` applies only when transcription runs;
a saved transcript in a different language (for example, an older Telugu one)
is transcribed again in the requested language.

Restart from a particular stage, using the saved upstream files:

```powershell
.\.venv\Scripts\python.exe .\pipeline.py 'https://www.youtube.com/watch?v=PHSsdHu2Er0' --top 5 --from-stage highlights
```

Accepted stage names are `download`, `transcribe`, `highlights`, and `render`.
`--from-stage` runs that stage and all later stages. To run exactly one stage:

```powershell
.\.venv\Scripts\python.exe .\pipeline.py 'https://www.youtube.com/watch?v=Xg2C5Q10dQo' --only-stage render
```

Use `--only-stage transcribe --force` to replace only the transcript. `--top`
applies to highlight selection; rendering uses the current clips array.
Missing prerequisites produce a clear error and a suggested command starting
from the required upstream stage. Corrupt cached transcripts stop with a
command to rebuild them, rather than being passed onward.

Every stage finishes before the next is called. The transcription worker
exits before highlight selection, and highlight selection verifies Ollama
unloading before rendering. GPU stages also check that Ollama is idle before
starting. An OS lock at `outputs/.pipeline.lock` rejects simultaneous pipeline
runs across threads/processes. The lock releases when a run exits or crashes;
the small file can remain on disk without blocking future runs. Standalone
stage commands and unrelated GPU applications should be allowed to finish
before starting a pipeline run.

If a stage fails, later stages do not run. The error names the stage and prints
an exact PowerShell resume command. The latest status, timings, outputs, error,
and resume command are saved atomically to
`outputs/<video id>/pipeline_report.json`. Ctrl+C records cancellation and
releases the pipeline lock after the current stage's cleanup. Stage artifacts
remain available for a restart. Returned final clip paths list only outputs
produced by the current run. A run that requests rendering fails if it cannot
produce any clips; it never reports successful video generation with an empty list.

The app and pipeline enable `ALLOW_DRAFT_CLIPS` in `config.py`. When no moments
pass strict editorial review, the selector renders the best available scored,
non-overlapping cuts as **draft clips**. The result warns that their context and
endings need review before publishing. Invalid timestamps, failed scoring JSON,
and cuts with fewer than ten spoken words cannot become drafts. Set this option
to `False` to require strict highlights only. The standalone `highlights.py`
command remains strict by default. If no usable cuts exist, the job reports an
error with the reason instead of showing Done with no videos.

### Python entry point for the website

`pipeline.run(url, top=5, language=None, progress_callback=None, *, force=False,
from_stage='download', only_stage=None)` is a synchronous function. Example:

```python
from pipeline import run

def on_progress(event):
    print(event['stage'], event['status'], event['message'])

result = run(
    'https://www.youtube.com/watch?v=Xg2C5Q10dQo',
    5,
    'te',
    on_progress,
)
print(result['clip_paths'])
print(result['stages'])
```

The returned dictionary is JSON-serializable and matches `pipeline_report.json`.
Each callback receives `video_id`, `stage`, `status`, `message`,
`elapsed_seconds`, `stage_seconds`, `completed_stages`, and `total_stages`.
Callbacks fire at stage boundaries and on completion/failure; the underlying
stages continue printing their finer-grained console progress. Counts describe
stages, not an estimated percentage of processing time. A failing callback is
warned about and disabled while processing continues. The website calls `run`
in its single background job worker.

Stage failures raise `PipelineError` with `stage`, `resume_command`, and
`report_path` attributes. A concurrent invocation raises `PipelineBusyError`.
Invalid arguments raise `ValueError`/`TypeError`; CLI failures exit nonzero.

Run the pipeline regression tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_pipeline.py -v
```

## Claude AI editor and faster rendering (December 2026)

With an Anthropic API key, Claude does the editorial work: it chooses the moments
and reviews them. In the same request it writes the titles, description and
hashtags. Without a key everything works as before with the local Ollama model.
Transcription and rendering always run on this computer.

### Set up

1. Create a file named `.env` in this folder (it is git-ignored) with your key.
   Copy the Claude section of [.env.example](.env.example) if you want the
   other settings too:

   ```text
   ANTHROPIC_API_KEY=sk-ant-...
   ```

2. For an existing installation, add the SDK (new installs get it from `setup.ps1`):

   ```powershell
   .\.tools\uv\uv.exe pip install --python .\.venv\Scripts\python.exe --cache-dir .\.tools\uv-cache 'anthropic>=1.17,<2'
   ```

3. Restart the website. The header shows **AI editor: Claude Opus 5.6** when the
   key is found, or **AI editor: local model** without one.

Only the keys listed in `.env.example`'s Claude and YouTube sections are read
from `.env`. The Claude key is sent only to the Anthropic API. It never reaches the browser, logs,
reports or job results.

| `.env` setting | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | (none) | Enables Claude. |
| `LOCAL_SHORTS_AI` | `auto` | `auto` uses Claude when a key is set; `claude` or `ollama` forces one. |
| `CLAUDE_MODEL` | `claude-opus-5-5` | Model for moments, reviews, titles and sound-effect plans. |
| `CLAUDE_FAST_MODE` | `0` | `1` asks for faster output at about twice the price, where the model offers it. |
| `CLAUDE_MAX_PARALLEL` | `8` | Requests sent at the same time. |
| `LOCAL_SHORTS_PUBLIC_CLAUDE` | `0` | Shared links use Ollama unless this is `1` (see below). |

### What Claude does

- **Moments:** the transcript is read in parts of up to 10 minutes, with one
  minute of overlap, and all parts are sent at once. Each proposed moment
  then gets its own review request, which scores hook, standalone context,
  emotion and ending, and returns three titles, a description and hashtags. The
  existing strict rules still decide what is kept: minimum score 8, complete
  sentences, no overlap, 20–90 seconds. A leading "so", "um" or "and" is trimmed
  instead of rejecting the whole moment. If too few moments pass, one extra
  search runs over the rest of the video.
- **Checks in Python:** every answer is structured JSON and is still checked
  locally. Moments must lie inside the transcript. A title's quoted evidence
  must appear in the clip, any number it uses must be spoken in the clip, and it
  needs one or two emoji and the video's script (Telugu, Hindi). A failed
  title answer is retried once with the reason.
- **Sound effects** (only when sound files exist in `assets/`) are planned in
  the background while faces are being detected.
- The job page shows each clip's score, why it was chosen, a description with
  hashtags and a copy button, and the number of Claude requests with their
  estimated cost.

Chaotic footage such as IRL streams rarely meets the complete-moment rules,
with Claude or Ollama. With **drafts** enabled, the best moments are still
delivered and marked for review.

### Speed

Measured on this laptop (RTX 5050 Laptop GPU, Ryzen AI 7 350):

| Step | Before | Now |
|---|---|---|
| Choose moments (12.5-minute video) | 201.7 s with qwen2.5:7b, 0 clips found | 45.8 s, 5 clips, 11 Claude requests, about $0.20 |
| Titles | One local model request after another, per clip | Written during review: no extra requests |
| Render 4 clips (170 s of 1080p60 AV1) | 154.1 s | 36.8–38.7 s |
| Face detection, per clip | 16–20 s | 7–10 s, 2 clips at once |
| Encode, per clip | 16–20 s | 5–10 s |

Transcription is unchanged and is now the longest step: about 403 s for a
30-minute video in accurate mode. Batched decoding with the same beam size took
112 s, but on that noisy stream recording 23% of its words differed from the
accurate transcript. So batched decoding stays opt-in, through the existing
`--fast` option.

Where the render time went:

- **GPU decoding.** The source is decoded on the GPU (NVDEC) for both face
  detection and encoding, and falls back to the CPU per clip if that fails.
- **Two clips at once.** Two clips render at the same time.
- **Earlier frame-rate filter.** The frame rate is reduced before cropping and
  scaling, so dropped 60 fps frames are never scaled.
- **No OpenCL drivers.** OpenCV no longer loads the GPU vendors' OpenCL
  drivers. They gave no benefit here and sometimes made finished render
  processes hang at exit.

### Cost

Opus 5.6 costs $4 per million input tokens and $20 per million output tokens.
A 12.5-minute video cost about $0.20, and the cost grows roughly with the length
of the transcript. Every job summary and `pipeline_report.json` shows the
request count and estimated cost.

### Privacy and shared links

- In Claude mode the **transcript text** of each job is sent to Anthropic. The
  video and audio never are.
- A shared link (`start_share.ps1`) lets other people start jobs. Those jobs
  use the local model unless you set `LOCAL_SHORTS_PUBLIC_CLAUDE=1` and accept
  that visitors spend your Claude credits.

### Settings and command options

- **`config.py`:** `VIDEO_DECODER` is `auto` (GPU when possible) or `cpu`.
  `RENDER_WORKERS` sets how many clips render at once (default 2; 3 was only
  4% faster in testing).
- **`pipeline.py`:** `--ai auto|claude|ollama` chooses the editor for one run.
- **`highlights.py`:** `--engine auto|claude|ollama` chooses the editor, and
  `--drafts` keeps the best moments if none pass.
- **`render.py`:** `--workers N` overrides `RENDER_WORKERS`.

```powershell
.\.venv\Scripts\python.exe pipeline.py "https://www.youtube.com/watch?v=VIDEO_ID" --ai claude
```

## Find a video automatically (December 2026)

**Find a video for me** on the main page answers two questions for a niche you
type, such as "personal finance":

- **What is trending this week?** The app reads the most-viewed English videos on
  the niche from the last 7 days: titles and view numbers only, nothing is
  downloaded. Claude names 3–5 hot topics, cites the evidence, and suggests a
  short idea for each.
- **Which video should I cut into shorts?** It ranks videos you may reuse by
  **shorts potential** (1–10: High, Medium or Low) with a one-line reason, and
  marks the **best pick**. **Make shorts from this** queues any of them.
  **Auto-pick and make shorts** queues the best pick in one click, with the
  page's *Requested clips* number.

### Where the videos come from

Only videos you may reuse are offered:

- **Creative Commons videos**, whose uploader chose YouTube's Creative Commons
  (CC BY) license. Reuse requires credit, so the app adds a credit line to every
  clip's description and shows it on the job.
- **My channels, or channels that allow clipping**: your own channel, or creators
  who give permission (for example through a clipping program). Enter one
  `@handle` or channel link per line. The latest 30 uploads of each channel are
  compared with that channel's usual views.

Cutting other creators' videos without permission leads to copyright strikes
and "reused content" demonetization, so the finder never picks them. The
trending list only reads their public titles and numbers.

### Set up the free YouTube key

1. Open [Google Cloud Console](https://console.cloud.google.com/) and create or
   choose a project.
2. Go to **APIs & Services → Library**, find **YouTube Data API v3** and click
   **Enable**.
3. Go to **APIs & Services → Credentials → Create credentials → API key**. Edit
   the key and, under **API restrictions**, allow only YouTube Data API v3.
4. Add the key to `.env`, beside the Claude key. No restart is needed: the
   finder reads `.env` again when it has no key yet.

   ```text
   YOUTUBE_API_KEY=AIza...
   ```

The key is sent only to Google, in a request header. It never reaches the
browser, logs or error messages. SEO Studio's public discovery uses the same key.

### How the prediction works, and what it costs

For each video the app collects views per day, likes and comments per view, age,
length and, for channels, views compared with that channel's usual (uploads
younger than 3 days are not compared yet). Claude weighs these numbers, whether
the video matches a hot topic, and how well it should cut into clips. Talking
videos with stories, strong opinions, surprising facts, emotion or practical tips
score high. Music, gameplay without talk, slideshows and compilations score low.
Titles and descriptions are treated as untrusted data. **The score is an
estimate, not a promise of views.** Without Claude, videos are ranked by the
numbers alone.

Only English videos of 4 minutes to 3 hours that are not live and not made for
kids are considered. Videos you already made shorts from move to the bottom and
are not auto-picked again.

| Per search | Cost |
|---|---|
| YouTube quota | About 202 of the 10,000 free daily units for Creative Commons; about 101 plus 3 per channel for channels |
| Claude | About $0.03–0.06 and 10–30 seconds for one request. A 7-video sample measured $0.03 and 14 s |
| The same search again within 15 minutes | Free: the saved results are reused |

On a shared link (`start_share.ps1`) the finder is off, so visitors cannot spend
your quota or credits.

From the command line:

```powershell
.\.venv\Scripts\python.exe .\discover.py "personal finance"
.\.venv\Scripts\python.exe .\discover.py "cooking" --channel '@yourhandle'
```

API: `POST /api/discover` with `{"topic":"...","source":"creative_commons","channels":[],"auto":false,"top":5}`
(`source` can also be `"channels"`) returns `trending`, `hot`, `candidates` (best
first) and `picked`. With `"auto":true` it also returns the queued `job`.
`POST /api/discover/use` with `{"video_id":"...","top":5}` queues one video from
the latest results and returns 202.

## Autopilot: from a niche to shorts ready to post (December 2026)

Type a niche in **Autopilot** at the top of the page, such as "space facts",
choose 1–3 shorts and a voice, and click **Make my Shorts** on the Shorts page:

1. **Trends:** the most-viewed English videos on the niche from the last 7 days
   (titles and numbers only). Without a YouTube key, Claude picks topics people
   search for in the niche.
2. **Script:** Claude writes an original 30–45 second script for each short: a
   hook for the first two seconds, short spoken lines, a hook title for the
   screen and a stock-footage idea for each line. Trending titles only inspire
   the topic; nothing is copied. Claims that need checking are listed, and money,
   health and legal topics get a disclaimer.
3. **Voice:** Kokoro, a natural voice that runs on this computer, reads the
   script. Choose from 6 English voices (US or UK, women and men). Without the
   voice model the Windows voice is used.
4. **Footage:** free Pexels stock video, one clip per spoken line. Without a
   Pexels key, shorts get animated colour backgrounds.
5. **Edit:** 1080×1920 with word-by-word captions, the hook title, a progress
   bar, background music that ducks under the voice, sound effects on the hook,
   cuts and ending, and loudness at −14 LUFS (YouTube's level). The music and
   effects are made by this app, so they are royalty-free.
6. **SEO:** title, description, hashtags, tags and a pinned comment, scored with
   SEO Studio's rubric (0–100), with tips.

When a short is ready, the page shows **Ready to post** with the best time to
post, the video, copy buttons, the facts to check, and downloads for the video
and its **post kit** (`post1.txt`: everything to paste, plus how to post). Click
**Alert me when ready** once to get a desktop notification and a chime; the tab
title also shows how many are ready. **I posted it** keeps track of what you
posted. Nothing is uploaded for you.

**Make: Clips from the best trending video** does something else: it runs
[Find a video](#find-a-video-automatically-december-2026)'s auto-pick for the
niche and cuts clips from the best video you may reuse.

### Set up

The Claude key in `.env` is the only requirement. For the best results, also:

1. **Natural voice** (about 350 MB, once; each file is checked against a known
   SHA-256 hash). `setup.ps1` already installs the voice package:

   ```powershell
   .\.venv\Scripts\python.exe .\download_models.py --voice
   ```

2. **Stock footage:** create a free account at [pexels.com](https://www.pexels.com/),
   open [pexels.com/api](https://www.pexels.com/api/) and request a key (it is
   free and immediate). Add it to `.env`:

   ```text
   PEXELS_API_KEY=...
   ```

   Pexels videos are free to use, also commercially, and credit is optional;
   the post kit lists the creators anyway. The key is sent only to Pexels, in a
   request header. The limit is 200 searches an hour; a short uses about one per
   spoken line, and repeated searches are reused from `outputs/autopilot/.footage-cache`.
3. **Live trends:** the same free YouTube key as Find a video
   ([set up](#set-up-the-free-youtube-key)). Each run uses about 101 of the
   10,000 free daily units.

No restart is needed after adding a key. The page lists what is missing under
the Autopilot form.

### Time and cost

Measured on this computer (RTX 5050 Laptop GPU), one 35-second short, colour
backgrounds:

| Step | Time |
|---|---|
| Claude writes the script and upload copy | 20 s, $0.04 |
| Voice (35 s of narration; the model loads while Claude writes) | 11.5 s |
| Edit (NVENC) | 6.2 s |
| **Total, niche to ready to post** | **38 s** |

Three shorts take about 2 minutes and $0.10–0.15 (an estimate: Claude writes
all three in one request, then each is voiced and edited). Stock footage adds
the download time; clips are fetched while the voice is recorded and are reused
later from the cache.

### Before you post

- **Check the facts** listed on each short. Claude is told not to invent
  numbers or quotes, but it can be wrong.
- **AI disclosure:** YouTube asks whether a video has *altered or synthetic
  content*. The voice is AI-generated, so choose **Yes** if you are unsure. The
  post kit reminds you.
- **Monetization:** YouTube does not monetize mass-produced or repetitive
  ("inauthentic") content. Each script is new, but a channel of near-identical
  AI-voiced shorts can still be refused. Add your own angle: review the scripts,
  vary formats, and sometimes use your own voice or face.

### Privacy

The niche and trending titles go to Anthropic (the script) and the niche to
Google (trends); each line's footage idea goes to Pexels. The voice and the edit
are made on this computer, and nothing is uploaded. On a shared link
(`start_share.ps1`) Autopilot is off, so visitors cannot spend your credits.

### Files, command line and API

Each run is saved in `outputs/autopilot/<run id>/`: `short1.mp4`, `post1.txt`,
`run.json`, the voice (`voice1.wav`) and the captions (`short1.ass`). The page
lists the latest 12 runs, also after a restart.

```powershell
.\.venv\Scripts\python.exe .\autopilot.py "space facts" --count 2 --voice am_michael
```

- `GET /api/autopilot`: the voices, which keys are set, and the latest runs.
- `POST /api/autopilot` with `{"niche":"space facts","count":1,"voice":"af_heart"}`
  returns 202 and the run. `GET /api/autopilot/<id>` returns its `status`
  (`queued`, `trends`, `script`, `voice`, `footage`, `edit`, `seo`, `ready`,
  `error`), progress and `shorts`.
- `POST /api/autopilot/<id>/posted` with `{"short":1,"posted":true}`.
- `GET /autopilot/<id>/short1.mp4` and `/autopilot/<id>/post1.txt`; add
  `?download=true` to download.

Two related changes: clips now also get the app's own music and sound effects
when `assets/music` or `assets/sfx` has no files of yours (switch off with
`CLIP_GENERATED_MUSIC` and `CLIP_GENERATED_SFX` in `config.py`), and NVENC now
encodes at a constant quality (CQ 21, at most 14 Mbps) instead of its 2 Mbps
default, so clips are sharper and somewhat larger.

## The presenter look: a filmed host and a picture for every sentence (December 2026)

A long video can be hosted by the channel's presenter instead of being built from stock footage: a man in a
black cloth face mask (eyes visible, bare hands), at a desk in a dark studio with red-lit shelves, the same in
every video. Tick **Masked presenter** next to the long-video options, or on the command line:

```powershell
.\.venv\Scripts\python.exe autopilot.py "personal finance" --long 10 --look presenter --voice am_shadow
```

- **He really moves.** He is a set of short video clips, made once on this PC from one photograph with the
  Wan 2.2 image-to-video model: explaining with his hands, counting on his fingers, leaning in, nodding, and
  sitting still and breathing. While the voice speaks a talking clip plays; in pauses an idle one. Every clip
  starts and ends on the same photograph, so they join without a jump, and the order changes per chapter.
  His mouth is behind the mask, so the voice never has to match moving lips.
- **Full screen at the key moments**: the hook, each chapter's title and opening sentence, and the goodbye.
  For everything else he shrinks into a red-framed corner window while the visuals play.
- **A picture made for every sentence.** Claude describes a photograph for each sentence; the pictures are made
  on this PC's graphics card (RealVisXL V5.0 Lightning, about 3 seconds each on an RTX 5050) and filmed with a
  slow camera move.
- **Real stock video where it truly fits.** If a footage key is set (Pixabay or Pexels), each part of a chapter
  is searched, and a clip replaces a sentence's picture only when a local model (SigLIP 2, free) agrees it shows
  that sentence's picture, on its thumbnail and on frames from the part that would be shown. At most about a
  third of the sentences; a walking clip is not used for "running". Clips used are credited in the post kit.
- **Real old film of the story's own time.** `oldfilm.py` searches a library of public-domain film on this PC
  (`assets/film_library/`) shot by shot: a story of 1900 gets a sea, a village or a steam train filmed around 1900.
  It is preferred over modern stock when it fits as well, at most two shots come from one film, and only the seconds
  used are fetched again from the sharper original scan. The description names the films and says that they show the
  time, not the people of the story. The library is made and extended with
  `.venv/Scripts/python.exe tools/film_library_build.py --films 130 --minutes 240` (free, runs on the processor, stops
  when the file `assets/film_library/STOP` appears; `--dry` only lists the films).
  What a person saw when looking through the films (wrong years, shots never to be used) is kept in
  `assets/film_library/review.json`. A film about one thing (a flood, a shipyard, a farm) has `only` there: words the
  sentence's picture must name before the film is offered at all.
  A shot with a stranger's clear face is never offered: beside the names of a story it would read as one of its people
  (`tools/film_library_build.py --faces` marks the films that were indexed before this rule).
  The library is asked for each sentence's whole picture, not for keywords, and a shot must really look like it
  (`mixer.FILM_FLOOR`): people nobody asked for, or another thing than the one named, are refused. So are strangers under a
  sentence that names a person of the story, and stock clips whose own tags name an animal nobody asked for.
  A film dated "1900 to 1942" by its archive counts as late as its last year (`--dates` reads it for films indexed before).
- **Music without holes.** A quiet bar in the music itself is lifted a little (`longedit.fill_lulls`), so in a pause of the
  voice it does not seem to stop on a phone. Planned dips and swells stay as they are.
- **Real footage of nature.** The same library holds public-domain landscape footage of our own time (storm waves, fog,
  snow, lightning, woods, graveyards; C. E. Price and the US National Park Service), made with
  `tools/film_library_build.py --scenery`. Only shots without people or modern things are offered to a story of the past,
  houses and deserts only to American ones, and the description calls it landscape footage, never old film.
  A clip the archive holds under two names counts as one, so a video never shows it twice, and a wide film's black bars are
  cut away. `review.json` can also correct what the picture model marked wrongly (`fix`: people, modern, built, desert).
- **It says when to look again.** A video that ends short of real pictures because the photo sites refused says, under
  "Before you post", from what time they may be asked again ("Look for real photos again after 08:45 on 26 December").
- **It asks the photo sites the right question, at the right address.** Small photos come from Wikimedia's thumbnail
  server (`archive.THUMB_HOST`); the old address refused every download on 25 and 26 December 2026. A story is searched by its
  plain name ("Flannan Isles", `archive.search_name`) and one word at most, never by a string of chopped words, and
  Openverse is asked once for the story's place and once for its region WITHOUT the Wikimedia copies
  (`ArchiveFinder._gather_elsewhere`), which is where the old postcard of the lighthouse was. Its free day is about a
  hundred questions, so nonsense searches cost real photos. Geograph's own site is never fetched (its terms).
- **Small real photos of the real place count.** 640x428 is enough for the story's own place (`OWN_FETCHED_SIDE`), and a sea
  chart is a map.
- **It waits for the photo sites.** Wikimedia, Openverse and Pixabay refuse downloads for a while when they have had
  enough. The app then waits as long as the site asks (up to 20 minutes a video, 40 for a told story) and looks again,
  instead of painting everything. A link to your channel in `.env` (`WIKI_CONTACT=https://...`) lets Wikimedia give more.
- **Painted pictures keep the story's light and time.** What happens by day is painted by day, a cold fireplace has no
  fire, an empty pole no flag, and people wear the clothes of the year. A painted picture is checked against its whole
  description, so a right one is kept instead of the picture before being held for half a minute, and a painted face a
  viewer could take for a real person is painted again from behind. A painted picture is never black-and-white unless its
  description asks for it: without colour it would look like a real old photograph. In a told story a picture stays about 4 to 7
  seconds, a big moment up to 12 with a closer look at the same photo.
- **Real recorded sound.** Sea, wind, rain, fire, trains, horses, crowds and old traffic are real recordings from the
  USC Optical Sound Effects Library (CC0), in `assets/sfx/real` with their sources; `tools/sound_library_build.py` makes
  the folder. Without it the app makes these sounds itself, as before.
- **Photos taken at the place itself.** For the places in the story `archive.py` asks Wikimedia Commons for photos by
  coordinates, so the real cliff, village or street is found even when its photo is not named after the case.
- **His voice** is `Shadow` (`am_shadow`): Kokoro's deepest voice mixed with a clearer one, then equalised.
- **The story voice.** The long story videos are told by an open voice (`storyvoice.py`): a volunteer's recording,
  given for making voices with (CC0, `assets/host/voice/README.md`), spoken by Chatterbox on this PC. Short sentences are
  said in one breath, every line is heard back by Whisper, and a line with a wrong word is recorded again. About 20
  minutes of work for 10 minutes of talk. `STORY_VOICE=channel` gives the stories the channel's own voice back.
- **The talking host.** A finished story video has a button, "Add the talking host" (`talkhost.py`): the invented man
  is filmed on this PC saying about a quarter of it to the camera, about 10 seconds at a time. Free, about 5 hours for a
  ten-minute video; it goes on where it stopped, and the video without him stays as it is (`long1_host.mp4` beside it).
- **Look for real photos again.** The photo sites refuse downloads on some days, and a video made then can fall under the 70%
  rule. Its script and voice are kept beside it (`again/`, `again.py`), and a ready video under the rule has a button that makes
  a second version from them: the same words and voice, a new search for photos, a new edit and new music. Free: Claude cannot
  be asked in that job, and the first version stays as it is. The notes give both shares ("Real pictures: 78% in this version...").
- **Small photos are enlarged** on this PC (`hdphotos.py`), never one with a person, a page or a map in it.
- **Other voice, optional.** `VOICE_ENGINE=kokoro` is the default and the channel's chosen voice. These settings
  go in the environment or `.env`; if Chatterbox cannot run, Kokoro takes over and the run says so.

  | Setting | Meaning (default) |
  |---|---|
  | `VOICE_ENGINE` | `kokoro` or `chatterbox` (`kokoro`) |
  | `VOICE_PACE_VARIATION` | how much the pace moves between sentences; `0` turns it off (`0.05`) |
  | `CHATTERBOX_MODEL` | `standard` or `turbo` (`standard`) |
  | `CHATTERBOX_DEVICE` | `auto`, `cuda` or `cpu` (`auto`) |
  | `CHATTERBOX_MIN_FREE_GB` | free graphics memory `auto` needs to use the card (`3`) |
  | `CHATTERBOX_REFERENCE` | a WAV to copy; empty copies `am_shadow`, `builtin` uses Chatterbox's own voice |
  | `CHATTERBOX_EXAGGERATION`, `CHATTERBOX_CFG`, `CHATTERBOX_TEMPERATURE` | delivery (`0.5`, `0.5`, `0.8`) |
  | `CHATTERBOX_SEED` | the same seed gives the same reading (`1959`) |

  Its log is `%TEMP%\yt_shorts_chatterbox_bridge.log`. Set `MUSIC_BANK=0` in the environment to use only the
  music made on this computer instead of the downloaded bank.
- **Install once**, all free:
  1. `.\.venv\Scripts\python.exe download_models.py --pictures` (picture model, about 7 GB);
  2. the video model (about 32 GB) and the clip checker, then film the host:
     `.\.venv\Scripts\python.exe hostgen.py` (minutes per clip; close other programs first, it needs about
     13 GB of free memory and the whole 8 GB graphics card). It writes takes to `assets/host/work/`; copy the
     best take of each move to `assets/host/clips/` (`talk-*.mp4` and `idle-*.mp4`: at least 3 talking, 1 idle).
  The host's photograph is `assets/host/master.png`; to change the host, replace it and film him again.
- The post kit tells you to answer **Yes** to YouTube's "altered or synthetic content" question: the host and
  pictures are made by AI, and realistic AI scenes must be labelled (the label does not limit the video).

### Real rooms, real storms and more than one view (26 December 2026)

* **The photo library** (`assets/photo_library`): no archive photographed the rooms of a story, so the app keeps real rooms of the
  right country and time from open-air museums. `tools/photo_library_museum.py get "Arnol Blackhouse=bedroom|inside"` fetches
  them from Wikimedia Commons, `sheet` lays them out, `take choice.json` lets videos use the ones somebody looked at and said
  what they show. A photo nobody looked at is never used. Each one keeps its maker, licence and credit. It stands on a line
  only when one of those words is the line's own first thing (a second thing counts for rooms), and never with a fire burning
  under "there was no fire". `only:Flannan` among the words keeps a photo for stories with that name.
* **Nothing modern in an old story**: the picture check also looks for helicopter pads, television aerials, hikers and motor
  boats in the photo itself, whatever its title says; animals are never a fill.
* **The place under its lines** (`_place_shots`): lines set out of doors by day at the story's place get its real photos before
  a painting, until 73% of the video is real. Never under a storm, at night, or where a thing must be seen itself.
* **More than one view** (`Match.more`): a line on screen longer than about 6.5 seconds is cut to another real photo of the
  same place instead of a closer look at the same one.
* **Storm lines take storm film** (`mixer.film_floor`): only a shot that is a rough sea before anything else.
* **Indoor things are painted indoors** (`imagegen.ROOM_THING`): a coat on a hook hung beside the moon.
* **American rooms**: `get "search:intitle:HABS intitle:kitchen intitle:interior=kitchen|inside@6"` asks Commons for the Historic
  American Buildings Survey's public-domain photographs (jail cells, cellars, attics, kitchens); their film borders are cut off.
* **A fresh photo before a repeat** (`_fresh`): a line whose photo was already shown gets one the video has not used; a photo looked
  at by eye is never shown twice, and a storm line that would repeat a photo is left to film.
* **A room stays in its own country** (`archive.at_home`): `in:Britain` or `in:America` among a photo's words keeps it for stories of
  that country (a jail in Iowa had stood in a Scottish lighthouse). Leave it out only for a thing that looks the same everywhere.
* **Long film for long lines** (`mixer.in_order`): of old films that fit a line about equally, the shortest one that lasts goes first.
* **Things the painter misread** (`imagegen.SLATE`, `SEA_BOOTS`, `STEAMER`): a chalk slate is painted as a small framed blackboard,
  sea boots as a pair of tall boots in a room, and "an old steamship" as a small steamer unless the line says it is a big one.
* **No light switch in 1900** (`imagegen.SHUT_DOOR`): a closed door in a hallway of before 1920 is painted as a plain old door by candlelight.
* **Old films are chosen last** (`AutopilotService._old_films`): they are on this PC, so they are looked at once a chapter's photos are
  known, and only for lines without one. Storm lines choose first; while the photos are late, a storm film is kept for a storm line.
  Only the websites are searched ahead (`FootageMix.online`).
* **A film a little too short comes in late** (`cutplan.STORY_FILM_LATE`): when a sentence and the silence after it last longer than its film,
  the picture before stays a few seconds more and the film ends on the next cut. It used to be left out.
* **The thing itself first**: a photo approved by eye that shows a line's own first thing goes before a view of the place that hardly
  looks like the line, and neither its tags nor its small preview can refuse it.
* **No half minute of paintings** (`archive._break_runs`): in more than four lines without a real picture, one whose words are out of
  doors by day gets a photo of the place. Letters of before 1940 are written with a dip pen (`imagegen.PEN`).
* **Film long enough for its line**: a film is only offered a line with a shot that lasts it. In `film_library/review.json`,
  `scenes` (one number a shot) says which shots of a film are different enough to be used in the same video.

## Long videos: 10-20 minutes in one click (December 2026)

In **Autopilot**, choose **Make: Long video (10-20 min)**, a length and a voice,
then **Make my video**. The app:

1. checks what is getting views in the niche this week (YouTube key, optional);
2. has Claude plan one video: title, thumbnail text, the promise, 7-11
   chapters with their key points, and the upload copy;
3. has Claude write **every chapter at the same time**, each knowing the whole
   plan (a cold open that hooks within seconds, body chapters that each answer
   one question and lead into the next, a wrap-up);
4. voices chapter 1, then edits it on the GPU **while chapter 2 is voiced**,
   and so on;
5. joins the chapters without re-encoding and mixes the voice at -14.5 LUFS
   (YouTube's playback level), music ducked under it and a whoosh on every
   chapter card;
6. makes the thumbnail, the subtitle file and the post kit.

**A long video needs real footage.** Without a stock-video key the app refuses
to start one: a voice over colour backgrounds is not worth the Claude credit.
Add a free Pixabay (or Pexels) key to `.env` (no restart needed); a Coverr key
is an optional extra and is not enough on its own:

```text
PIXABAY_API_KEY=...    # pixabay.com/api/docs: sign in, the key is shown on the page
COVERR_API_KEY=...     # coverr.co/developers: sign in, Profile > API, add an app
PEXELS_API_KEY=...     # pexels.com/api (new keys were paused in December 2026)
```

With more than one, results from the libraries are mixed, so the footage is
more varied and gaps are rarer. Pexels and Pixabay are free for commercial use
with no credit needed; the post kit lists the creators anyway. Coverr is asked
only for real filmed clips (never AI-made ones). Its free plan allows 50
searches an hour, after which the other libraries carry on alone, and it asks
for one "Videos by Coverr" line in the video description, which the app adds
to the description whenever a Coverr clip is in the video. Footage from other
people's YouTube videos is deliberately not used: it brings copyright claims
and YouTube's "reused content" refusal for monetization.

What makes it look made by a person, not a template:

- **Footage chosen like an editor would.** Stock libraries match loose
  keywords: a search for "calf raises" returns cows first. So the app does not
  take the first results. For every segment Claude writes several short
  searches; then a **director** step (`director.py`) reads what each of the
  candidate clips is tagged with and picks only clips that fit what is being
  said, in the right sense of the words. Claude then **looks at a preview
  picture of every pick** and throws out the dark, blurry, off-topic and
  artificial-looking ones. Clips marked AI-generated or low quality by the
  library are never considered, and a clip that opens on black is dropped
  after download. `shots1.json` in the run's folder records what was searched
  and shown.
- **A fitting clip beats a random one.** The picture changes about every
  4.5 seconds when enough clips fit; with fewer, each is held for up to 9
  seconds or shown again at a later moment. No clip is used in two places of
  a video unless a segment has nothing of its own.
- **No colour backgrounds.** Chapter cards sit on the chapter's own footage,
  out of focus and dimmed, and the first shot comes into focus as the card
  leaves. The thumbnail uses the picture the director found most eye-catching,
  at its clearest moment.
- **Quiet captions.** Over footage, the headline is a small lower-third that
  leaves after 5.5 seconds, and key points appear one at a time, so the picture
  stays clear. Subtitles are optional (**Burn subtitles**; the subtitle file is
  made either way).
- **A script that sounds spoken.** Varied sentence length, "you" and "we",
  everyday examples, and a list of stock AI phrases it must never use.
- **Sound design.** A riser into every chapter card with a hit as it lands, a
  soft whoosh when the topic changes, a pop for each key point, and music that
  changes bed from chapter to chapter with a cross-fade. All sounds are made by
  `sounds.py`, so they are free to use.

The result card has the player, the thumbnails, the chapter list, copy buttons
for the title, description (with chapter timestamps), tags and pinned comment,
and downloads for `long1.mp4`, `thumb1.jpg` to `thumb3.jpg`, `captions1.srt` and `post1.txt`.
The post kit explains each upload step, including the custom thumbnail (needs a
verified channel) and the subtitle upload.

### The first two minutes

Most viewers decide in the first two minutes whether to stay, so chapter 1 is
planned beat by beat and checked before it is voiced:

| Time | Beat | What it does |
|---|---|---|
| 0:00-0:10 | Hook | One concrete line that proves the title, chosen from three hook styles. |
| 0:10-0:30 | Stakes | Why it matters to you, and the main reason to click away, answered. |
| 0:30-0:58 | First payoff | A real answer to the title, given in full. |
| 0:58-1:18 | The turn | "But..." raises a bigger question, asked once. |
| 1:18-1:55 | First step | Starts answering that question at once; chapter 2 carries on. |

The beats are timed at the voice's real speed. These prompts were tested
against the earlier version: 18 blind side-by-side judgments across six niches,
17 of them preferring the new version. Judged retention at 2:00 rose from about
35% to 52%. Viewers left at lines that only advertise what is coming ("coming
up", "later on", "stay with me") or that ask the same question again, so the
prompts forbid them.

After Claude writes chapter 1, a free check (no extra cost unless it fails)
looks for a greeting, the channel name, "subscribe", the title said again, a
first sentence over 24 words, the wrong number of beats, a wrong length, a
first answer that starts after about 0:38, history before the first answer,
and talk about the video instead of the subject. An opening with a hard
problem, or three small ones, is sent back once with the list. The better of
the two answers is used, and anything still wrong is shown on the result
card. The card also shows the planned opening and which promises are paid in
which chapter.

**Measure it.** After posting, type what YouTube Studio shows as still watching
at 0:30, 1:00 and 2:00 into the result card (`POST /api/autopilot/<id>/retention`).
The app averages your channel's numbers by hook style and shows Claude which
styles hold your viewers best when it plans the next video.

### The idea list

Each niche has a ranked list of video ideas (**Ideas** panel in Autopilot), so
the channel does not run dry or repeat itself. Ideas arrive three ways: six
with every long-video plan, the trending topics of a video search, and **Find
more ideas** (one Claude request, about $0.10 and a minute), backed by free public
signs of demand: what did well on YouTube this year, what people ask on Q&A
sites, and how often Wikipedia pages are read. It can be used once every 10
minutes per niche.

Every idea is scored on demand, how strongly it can open, and how different it
is from what the channel already made. Ideas that cannot open strongly are left
out. Press **Make this video** on one, or **Skip**. A made idea is never suggested again, and
Claude is shown the channel's earlier videos so it does not repeat a subject or
angle. YouTube numbers are used only for ranking, are deleted after 30 days
(YouTube's developer policy) and never reach the page. The list is saved as
one small JSON file per niche.

`GET /api/topics?niche=...`, `POST /api/topics/refresh` with `{"niche": "..."}`,
and `POST /api/topics/<slug>/<id>` with a status (`new`, `reserved`, `made`,
`skipped`). These are for the owner only: a shared link cannot spend Claude
credit on ideas.

### Thumbnails made for you

Every long video gets **three thumbnails** (`thumb1.jpg` to `thumb3.jpg`,
1920x1080), each testing a different reason to click. Claude suggests the three
hooks in the same plan request, so they cost nothing extra:

- **Face:** a person with a clear, real feeling: the host in the presenter look,
  a person from the footage otherwise.
- **Number:** the most striking figure the video says, big in a yellow box.
- **Object:** one thing or place that sums up the stakes, with no face.

The words are 1-4 big capitals next to the picture, never a repeat of the
title. Each one is checked before it is saved: readable at the size of a phone's
list (168x94), clear contrast, away from YouTube's time badge and progress bar.
The best one is `thumb1.jpg`. The footage look uses real frames of the clips in
the video. The presenter look uses the host, the video's own pictures and up to
four new ones, painted while the picture model is still loaded (at most 45
seconds of painting).

**Test & compare.** Upload `thumb1.jpg` as the thumbnail. Then, on a computer:
YouTube Studio > the video > Thumbnail > Test & compare, and add `thumb2.jpg`
and `thumb3.jpg`. YouTube shows each to viewers for a few days up to two weeks
and keeps the one people watch longest after clicking. The post kit has the
steps, and the result card shows all three at phone and computer size, on dark
and light pages.

**Honest by design.** A number on a thumbnail must be said in the video, or it
is left out. Hype words (SHOCKING, EXPOSED, SECRET and similar) are dropped
unless the script says them, and so are names it never says. The post kit lists
each thumbnail's hook with the moment the video pays it off: check each one
before posting.

Each short also gets a 9:16 cover (`cover1.jpg`): a frame from its first
seconds with the hook on it. The post kit names the second it comes from, so
the same picture can be picked in the YouTube app. Shorts cannot be A/B tested.

The thumbnails use the free Anton font (SIL Open Font Licence). Download it once,
with a small face finder (under 1 MB in all):

```powershell
.\.venv\Scripts\python.exe download_models.py --thumbs
```

Without it a Windows font is used. **A thumbnail can never fail a video.** If
the designer has a problem, the app makes the simple thumbnail of before; if
that fails too, the video is still ready and the post kit says to pick a frame in
YouTube Studio. A cover that cannot be made never touches its short.

### A told story makes itself (28 December 2026)

A true story told on the channel (`youtuber/story.py`) needs nobody between the click and the finished file:

- **No stop for approval.** The plan is still shown on the page, but the app writes on. `STORY_APPROVAL=1` in `.env`
  brings back the stop after the plan.
- **Told twice.** After the scenes are written one by one, Claude tells the whole story once more in one go, and a second
  request, which only listens, keeps the better telling. Every fact check runs on the one that is kept.
- **$4 of Claude for one long video** (`CLAUDE_RUN_HARD_CAP`; 60 cents for a set of shorts): at that sum no new request
  is started. A 10-minute story is expected to cost $2.30 to $2.90; the real cost is in `run.json`.
- **No answer is cut short by the app** (1 January 2027). Every request is sent with all its model can write (128,000
  tokens on Fable 5.2 and Opus 5.6, `claude_ai.MODEL_MAX_OUTPUT`), after a story plan was cut off at 16,000, paid for and
  thrown away. The price: an answer that runs far past its estimate is paid in full, so a video can end over the $4.
- **The story is chosen by what can be shown.** Before Claude is paid, the free real pictures of up to 6 waiting ideas are counted
  (`archive.photo_supply`), and the first with 25 or more is made. The count leaves out what the search would refuse: actors in a
  play or film about the case, the backs of postcards, another ship of the same name. An idea that is only a sentence is
  counted by its Wikipedia article. A count takes about 40 seconds and is kept for 30 days.
- **No picture stands too long.** When a chapter's shots are laid out, every picture that would stay longer than 8 seconds,
  a real photo or a painting, is left for a moving film shot and comes back after it (`cutplan.standing`, `cutplan.cutaways`).
  Where the film library has nothing that fits, the picture stays.
- **A new name gets its own face where the sentence turns to that person** ("..., and the radio operator, Robert LaMotte"), not
  only when the name itself is said (`cutplan.faces_on_names`).
- **The end is not given away.** A photo of the wreck, or of something found in it, is not shown before the story gets there,
  even when a person's name is in its title (`archive.too_early`).
- **Pictures of the kinds of things in the story** (`kinds.py`): where no picture of the thing itself exists, the search
  looks for the same kind of thing from the same time (a brig, a parlour, a dugout). The description says so.
- **The app looks at its own pictures** (`youtuber/lookover.py`): Claude sees every chosen picture beside its line, and a
  wrong one is taken out and searched for again. It can only take pictures away, never let in one that a check refused.
- **And at its own paintings**: each chapter's painted pictures are shown to Claude beside their sentences. One that is
  plainly wrong (a steamer for a sailing ship, a melted hand) is painted again from simpler words and looked at once more;
  wrong twice, it is left out and the picture before stays.
- **Old films of the story's places and time** (`storyfilm.py`) are fetched while Claude writes, at most 5 films and
  12 minutes. No shot of them is shown until the app has looked at all of them (`assets/film_library/looked.json`; what a
  person saw is in `review.json`). `STORY_FILMS=0` switches the fetching off.
- **A photo that would stand still for more than 8 seconds** is left for film of the same surroundings and come back to.
- **A child of the story is never painted, and nothing is made up for it** (`fearcheck.scene_safe`): "a woman and a small
  child on a ship's deck" is painted as the woman on the deck, a child alone as its place with nobody there. Before, such a
  line became a shoe on some steps, whatever the story was. The same for a body: the place, without an invented lantern.

### What a viewer noticed, and what the app does about it (29 December 2026)

Two free test videos were watched like a viewer would, and every fault went into the rules:

- **Sound of the place** (`youtuber/scene_sound.py`): each scene has the sound of where it plays (engines in the bomber, wind in
  the desert, never waves there) and of what is done (steps, a radio). Only recordings that were listened to are used.
- **Things first** (`archive.py`): a sentence about a thing ("a pair of flight boots") is not told over a photo of empty
  scenery. It is painted instead, as long as 78% of the words keep a real picture. A thing of another war is refused.
- **Night**: old film shot by day is turned into night once, not twice, so the opening can be seen on a phone.
- **The voice** (`storyvoice.delivery`): a new thought starts a little louder and higher and sinks as it runs on. After a held
  silence the voice is close, soft and slower. It is small on purpose: it stays one person.
- **The melody of the voice** (`melody.py`): real readers move 7.6 to 11.1 semitones inside a sentence, the voice moved about 5.
  Flat lines get a larger melody; the words, the timing and the sound of the voice stay. He is flatter in a quiet moment.
- **The flow of the voice** (`storyvoice.flowing`): it stopped 29 times a minute, at almost every comma; real readers stop 17 to 21
  times. Small stops are talked through until he has spoken for about two seconds, and the words get the time instead.
- **The music** (`soundstyle.slow_rises`): it comes up slowly over the half minute before a held moment and is thin when it lands.
- **Captions** never break after "is", "about" or "he", never inside a name, and keep "Saginaw, Michigan," together.
- **Titles**: two for somebody who never heard of the story and one with the name people search for. All three are in `post1.txt`.
- **Thumbnails** show what their words name. Boots that should stand empty are painted again when they are on somebody's legs.
  Every idea gets a try: one that no painting fits is tried with the video's own pictures.
- **Name labels** say who somebody is: the name, and the job under it ("the radio operator"), as the script's fact sheet gives it.
- **Music that knows the place** (`sounds.setting_of`): a chapter in the desert takes a desert track, one in a hangar an industrial one.
- **Music refills itself** (`musicbank.refill`): when a long video is done and a mood has fewer than 10 unused tracks, new ones are
  made for about 20 minutes, free, on this PC. The next video stops it. `MUSIC_REFILL=0` turns it off.
- **The voice goes back to the graphics card** (`tools/chatterbox_bridge.py`): a full card used to leave it on the slow processor
  for the rest of the chapter.
- **Old films on tinted stock** (yellow for a day, blue for a night) are shown in grey like the rest.
- **A new old film waits** until somebody has looked at every shot of it (`assets/film_library/review.json`). Until then no video uses it.
- **A livelier reader** (`storyvoice.SETTINGS`): the voice engine itself now speaks with more expression and less even pace.
- **No picture stands for half a minute** (`youtuber/cutplan.looks_back`): a picture over 15 seconds is left once for one shown earlier.
  A painting that fails takes a neighbour's picture only when nothing else in the chapter fits.
- **A portrait lies over the scene before it** (`moves.grounded`, `scene_look.ground_of`): soft, dark and slower than the photo, instead of
  a black table. The photo ends above the subtitles.
- **A closer look keeps the subject** (`moves.subject_spot`): the clip checker finds the plane, ship or person in a photo, and the camera
  goes there when the old spot (the most contrast) would leave it out. Deserts, skies and papers keep the old spot.
- **The third look at a photo is the whole photo again** (`cutplan.STORY_CLOSER`), so two cuts in a row never look the same. A job title
  beside a portrait takes two lines before it touches the photo (`longedit.name_label`).
- **Film for crime stories** (`assets/film_library`): police, a crime laboratory, newsrooms, presses, hospitals, fires and night streets of
  1915-1960, every shot looked at by eye. A later film picked by hand counts only when the reviewed public-domain list has it too
  (`tools/film_library_build.with_early`).
- **The story choice counts the film library** (`autopilot._film_help`, `oldfilm.of_the_time`): a story of the 1870s-1970s that names its
  year may have 8 photos fewer of its own (17 instead of 25), because the library has film of its time. Under 8 photos nothing helps.
- **Music sits 12-14 LU under the voice** as the style asks (`edit_style.json`, `bed_gap_lu_before_duck` 7.8, handed to `longedit.assemble` as `bed_gap`): it was 13-16
  before, because the mix used its own 9.0 whatever the style said.
- **A painted plane gives way to film of the real kind** (`autopilot._film_takes`, `painted`): a line that shows the plane from outside gets up
  to three shots of the story's own type from the film library.
  A painted ship seen from outside gives way to one shot of a real one (`oldfilm.ships`), when one fits that well.
- **A picture that nothing breaks up** is left for a real photo of an earlier chapter that fits what is said (`cutplan.looks_back`, `earlier`,
  `suits`), and a man's portrait is never cut to itself when his name is said (`cutplan._same_photo`).
- **Left out:** calm fields for a sandstorm (`archive.DUST_STORM`), photos that are mostly a museum's notice (`archive.a_notice`), embroidered or
  ceremonial things for plain ones (`kinds.NOT_IT`).
- **People wear what was worn then**, on thumbnails too (`imagegen.period_dress`): airmen of 1915-1955 their leather jackets.
- **An old film starts sharp** (`mixer.sharp_from`): the blurred frames at its start, a blend from the scene before, are skipped.
- **Thumbnails stay in the place of the story** (`thumbs.elsewhere`): a desert story is never sold with a picture of a beach.
- **Night thumbnails are moonlit** (`scene_look.moonlit`): real photos under words of the night get dark shapes against bright clouds, smoothed only as far as the photo is grainy. A photo that shows the whole thing leads before one that cuts it (`thumbs.CUT_BEHIND`).
- **Any real photo, except 18+** (`archive.content_safety`, `archive.unsafe_words`; the owner's rule of 29 December 2026). Nudity, wounds, autopsies, morgues and the dead plainly shown stay out: YouTube shows those to adults only. Wrecks, portraits of victims, crime scenes, graves, trials and front pages are used. Painted pictures keep their own, stricter check (`imagegen.body_flags`).
- **The ending is not given away** (`archive.shows_the_dead_early`). A photo of the dead, their flags or their graves waits for the line that tells of it.
- **The found wreck is the reward** (`archive._the_wreck`). Once the lost plane, ship or train is found, its real photos carry those lines, and the
  last picture of the video is the whole wreck where it lies. The two texts in `WRECK_TEXTS` tell the wreck from a museum's wheel or window.
- **He is seen until his diary is said** (`kinds.PAGE_SAID`, `cutplan.faces_on_names`). A line that introduces somebody by first and last name and
  ends on their diary or letter shows the face with the name, then cuts to the page on the word.
- **What is said to be done is seen done** (`oldfilm.acts`). `act` (words of the sentence) and `order` (shot starts) in `review.json` tie a film to an
  action: men stepping out of a plane's door, parachutes opening under it (newsreels of 1944 and 1945). The story's own photos still come first.
  `tools/film_library_build.py --keep FILM 344.4-347.4` adds a shot that a person has looked at and the checks had dropped.
- **Words stay where they were heard** (`voice.heard_words`, `cutplan.retime`, `again.heard`). The story voice is heard back, so each word has its real
  time (right to 0.01 s). The edit used to move them to the pauses, a step made for Kokoro: half the words, with their captions, names and cuts, came
  more than 0.25 s late, in the video of 27 December too. `outputs/app_trial/word_times.py RUN FROM TO` measures it.
- **Captions keep small groups together** (`youtuber/screen_text.py`): "comes on", "in it", "four hundred and forty", "one after another".

### View potential: which story, which title, which thumbnail (29 December 2026, evening)

Every told story used to show "View potential 5/10". That was a number written into the code; nobody had measured it. Now:

- **The rating is measured** on the finished video (`potential.py`): the story (how many people read about it in a month), the title, the
  thumbnail, the first half minute, and picture, cut and sound. The website shows each part with its reason. It is the app's own
  estimate, never a promise of views. The Lady Be Good measured 5.4, held back by its story (3.9) and its thumbnail (3.2).
- **The story counts most.** Nine stories were compared with the usual views of the long videos about them: readers of the article put
  them in nearly the same order (rank correlation 0.73; a small sample). The automatic choice now weighs readers and pictures together
  (`topicbank.best_idea`); before, a story with 31 photos beat one six times as many people care about. The six most promising of the
  list's first 18 ideas are looked at. A list with fewer than four stories that are both famous and showable is topped up, free, with
  such ones (`STRONG_CASES`, `TopicBank.top_up`): Amelia Earhart, Bonnie and Clyde, the Hindenburg... Each is offered to a list once, and
  the safety gate still looks at every one. (That gate took the year a wreck was found for the year it was lost and refused the USS
  Indianapolis of 1945 as too recent; fixed the same evening. Recent deaths stay refused.)
- **The title.** A story most people know (30,000 readers a month) has its name in the title. One hardly anybody knows opens with the odd
  thing, and the title with the name is offered for YouTube's title test (`autopilot.story_title`). Before, the app put the unknown
  name in front of the good title.
- **The thumbnail** may show the story's own people when it happened at least 50 years ago (`thumbs.people_sources`): a real face on the
  right, the words on the dark left, never words that accuse or name a death. Strangers' faces stay out.

**What the free test video of that evening showed, and what changed** (watched shot by shot):

- *The wreck itself was missing* while "two geologists spot a plane" was said: one picture for 17 seconds was priced as too long, so the
  edit left it out, although two more views of the wreck were there to cut to. A photo with other views may now fill its own sentence,
  and passing over the story's very own thing costs far more than passing over a landscape (`cutplan.story_shots`, `STORY_PASSED_OWN`).
- *A closer look went to some houses* and lost the man on his parachute: a parachute is now a subject the camera knows (`moves.SUBJECTS`).
- *A film made night was nearly black* (mean 32 of 255): its light was measured on its first picture, a white cloud. It is now measured on
  six pictures from all over the shot (`scene_look.NightFilm`, `presenter._glimpses`), still once, so nothing flickers.
- *The camera read a museum's notice* instead of the life vest behind it. A photo of the shelf can be given a cut by whoever looks at it:
  the word `"cut:left,top,right,bottom"` (shares of its size) in `assets/photo_library/review.json` (`archive.cut_by_eye`).
- *A night thumbnail looked like a negative*: a small scan somebody had sharpened has a white line along every edge, and the moonlight
  lit them. Such lines are laid flat first (`scene_look.moonlit`, `HALOS`).
- *The check called good cuts wrong*: a cut a tenth of a second before the next word is on the beat, not inside a word
  (`editcheck.CUT_LEADS`). And a story whose readers were not known was rated as average: they are asked for now (`TopicBank.readers`).

**Captions on the word** (29 December, late): the Kokoro voice does not tell when it says a word, so its captions were a share of the line and
came 0.15 to 0.19 seconds late, one in ten more than 0.36 (40 sentences, two voices). The finished lines are now heard back by a small listener on
the processor (`storyvoice.timed`, faster-whisper base in models/): within 0.06 seconds of the large one, which itself is 0.04 from the sound.
It takes about 7 seconds for a minute of voice, on Shorts and long videos alike. `VOICE_WORD_TIMES=estimate` switches it off; without the
model or after a failure the estimate is used.

**Books of the time** (`bookplates.py`, 29 December, night): a famous old case has few photos on Wikimedia Commons, and the books printed about it
then are full of them. "The Holmes-Pitezel Case" (1896) has the father, the three children, the houses, the spade and the letter in which a girl
writes "Howard is not with us now". For a story from 1840 to 1929 the Internet Archive is asked for books that name its people; only books
`archive.ia_licence` calls free are used (printed before 1930, scanned by an American library). A page with nothing but a few words is a picture with its
caption: that takes five small requests for a book, kept in `books/` of the photo cache, and a page is fetched only when a line may show it. The
picture is cut out of its page and cleaned of the dots of the print (`crop`); a letter stays a whole page (`sheet`). What the scanner
misread is put right from the book's own words. The credit names the writer, the book and its year. It cannot help a story from after 1929.
Tried on real cases, 29 and 30 December: H. H. Holmes 11 pictures, the Titanic 27, the Donner Party about 15 (the survivors' portraits), the
Johnstown flood 9; Belle Gunness and the Iroquois Theatre none. With them a short outline of the Holmes story came out 86% real. The story
chooser counts them too (`bookplates.count`). A book must say two of the story's names often, so one about another Smith is left out.
Wide photos were printed sideways to fill the page: the side the caption stands on is the picture's bottom, and it is turned upright. Of two
pictures on a page the upper one is taken (its caption comes first), and a drawing that cannot be told from its page is left out. Checked by eye on
43 pages of three books (30 December).

**The very thing, and how long a picture stays** (30 December, night):

- *The thing itself.* A pair of flight boots and a canteen were painted while real ones lay in the photo library: it was only asked for lines
  without a photo, and these had one, of empty sand. Now a line about a thing gets the library's photo of that thing before the painter is asked
  (`ArchiveFinder._the_things`, `THING_SURE`; measured on 82 photos and 22 things). The library has 106 photos, all looked at by eye, among them
  poison bottles, handcuffs, old keys, a barred broken window, a bank vault and a doll.
- *More kinds of things are asked for* (`kinds.py`): suitcases, keys, padlocks, handcuffs, medicine bottles, cellars, attics, wells. Not a cap,
  boots, a wallet or anybody's album or newspaper: they say whose side somebody was on or carry a stranger's words, so they only come from the
  library.
- *An almost empty photo* stays 5 seconds at most (`pictures.bare`), and a short sentence in a big scene may take its picture with it
  (`STORY_SHORT`): one empty dune stood for 16.7 seconds while the crew's own photos waited.
- *Cuts fall between words* (`cutplan.between_words`), and a face comes at the first name, not at the surname.
- *The thumbnail's face.* The main person's own portrait is tried first and counts more the larger the face is; the script's writer is told which
  real photos there are, so its thumbnail ideas can use them.
- *No man's name under a group* (`archive.face_of`, `a_crowd`): a photo of nine men, filed under the pilot's name, carried his name. A photo with
  three or more faces of about one size never does, whatever its title says.
- *The pages of a diary in their order* (`_in_page_order`, `_page_when_said`): "Toner Diary1" and "Toner Diary2" follow the story, the last page
  where it is read out last; the photo of what is told first stands until the voice comes to the page.
- *What lies under a large category* (`CommonsSource.tree(under=True)`): Wikimedia lists the inner categories after the last file, so a category
  with more than 200 photos seemed to have none. For the B-24 that hid 25 of them, among them its cockpits. One more request asks for them.
- *Its own cockpit* (`INSIDE_IT`): the inside of a machine of the same type may be a photo of today, on a line set in the cockpit. The cockpit of
  another plane is then not used: that of a Finnish airliner of 1932 stood in the first half minute.
- *Nothing built over the sea* (`in_the_wild`, `BUILT_FLOOR`): a parachute over the barracks of an airfield is not shown for "they're over the sea".
  Nor is one that lies on the ground shown for a man still in the air (`CHUTE_LABELS`, `IN_THE_AIR`).
- *The people's own pages* (`CommonsSource.person_pages`, `_gather_people`): a story's article links to the right person ("Edward Smith (sea
  captain)", not another Smith), and that page gives his portrait and the archive category filed under his name. Before, Harold Bride of the
  Titanic was read as a *place*, so the photo of him being carried ashore could stand on no line, and her captain was painted. Nobody living.
- *The story's own category by the short link* (`_its_categories`): large articles link to it with "c:" and not "commons:". Nothing of the
  Titanic's own category was read for that.
- *A photo of one moment waits for its sentence* (`their_moments`): Bride carried ashore stood in the first sentence and gave the end away.
- *The ship herself* (`the_ship_itself`) stands where the picture is of her, with the man's face over it at his name; *the other ship of the
  story* is shown by her own photos, also when they are filed under a city (`names_the_story`, `other_ships`).
- *Which inner categories are read* (`MADE_OF_IT`, `THE_THING_ITSELF`): views, interiors and the event before films, copies and monuments.
- *No stranger of the same name* (`_gather_people`), *no random room for "Phillips didn't make it"* (`_any_room`), and old postcards without their
  card and the handwriting on it (`card_print`).
- *One picture once* (`one_of_each`), *no diagram as a photo* (`drawn_by_computer`), *no photo of the sunken ship for the one that came to help*
  (`wrong_ship`), and *a photo of the crew only for all of the crew* (`SOME_OF_THEM`).
- *Moonlight* (`scene_look.night`): what is bright in a night photo shines and what is dark is nearly black. Before, a white parachute was as grey
  as the ground under it. Thumbnails keep the even curve their own effect was measured on.
- *Who has no portrait* is shown once among his crew when his full name is said, without a name on the photo.
- *Two scans of one photo* (`the_same_scan`): a newspaper's crop and the library's print of one photo count as one, so it is not shown in two scenes.
- *Who is gone* (`_who_is_gone`): "Phillips didn't make it" shows him once more, though his photo was used when we met him.
- *The wreck only for the wreck* (`THE_WRECK`): the captain's bath tub on the sea floor in 2004 stood under a sentence about the night of 1912.
- *A photo before a drawing* (`PHOTO_FIRST`), when both show what the sentence says; no cartoons or figures of Death as a further view (`AN_IDEA`).
- *The story's other pages* (`story_pages`): the article of the Titanic links to "Sinking of the Titanic", "Lifeboats of the Titanic" and "Iceberg that
  sank the Titanic", that of Lizzie Borden to "Lizzie Borden House". The pages of what happened and of what the script talks about are read, too,
  five at most. No film, song or book of the same name.
- *The title is the thing* (`TITLED`, `what_did_it`): the photo called "Titanic iceberg" comes before a cartoon with ice somewhere in its description, and
  "suspected of having sunk the Titanic" in its description no longer keeps it from the sentence about the warnings.
- *A new photo before a repeat*: where another photo is good enough for the sentence, none is shown a second time (a person's face and the very place
  of the sentence may come back).
- *People known by initials* (`by_initials`): "H. H. Holmes" is "Dr. Henry Howard Holmes", and not Sherlock Holmes. Before, nobody with initials had a portrait
  where we meet him, a face at his name or a name on the screen. His portrait was taken for a group, too: it is filed under "Men wearing hats".
- *The execution waits for its sentence* (`SHOWS_DEAD`), and a house "where Holmes murdered Pitezel" is a house, not a picture of Holmes.
- *Extra pictures of the same town* (`another_town`, `built_since`, `A_BOOK`): no hotel in Chicago as a second look at a house in Cincinnati, no post office of
  2016, no title page of a book. Only a story that happens on open ground ends on it (`OPEN_PLACE`), and never on a drawing; "Fall River" is no
  river (`IN_TOWN`). Another town is asked only of a picture of something built (a hotel, a street): half of all photos are filed "in" or "of"
  something, and the dunes of the Great Sand Sea under "Safari in Siwa".
- *What the test video of 30 December, 09:06, showed* (round 60; each has a test that fails on the code of that morning):
  - *No flicker before a face* (`cutplan.FACE_LEAD`): who is named within two seconds of a picture's start is there from its first word. The night
    sky stood for 1.2 seconds before the crew at "John Woravka".
  - *Not the same nine men again* (`_faces.group`, and in `cutplan.faces_on_names`): the crew's photo for a man without a portrait is not the one the
    sentence before or after shows; a man named alone goes without one then. It had been 12 seconds of one photo with a second of sky in between,
    and 18 seconds of one photo over the end of a chapter.
  - *One photo of the crew a sentence* (round 61, `_faces`: `home`): in a sentence that lists several men, those without a portrait share one photo
    of the crew, and it is the sentence's own picture where it gets one: the nine men, a face, the same nine men, a face. Three crew photos had taken
    turns inside one sentence.
  - *Whoever a sentence names keeps his own portrait* (`_fresh`): "Howard's eight." had the title page of a book since round 57, because "Nellie and
    Howard" had shown his portrait two lines before. A book's title page is never a photo that "looks like the line" (`_unshown`).
  - *"Rip's" is no place* (`read_line`): six sentences were searched for a place called "Rip'S", one for "That'S".
  - The weak spots of that video in the desert scenes came from the search itself: on the same kept photos the rules of the day before and of that
    morning choose the same pictures for every desert sentence. Which photos a search brings back differs from run to run
    (`outputs/app_trial/lady_pool.py` keeps a pool, `again_lady.py` chooses from it again without the network).

**Stories about people** (29 December, late; tried for free on a stand-in outline of "Bonnie and Clyde", nothing written or paid):

- *Whose face it is.* People were known by surname alone, and three of this story are called Barrow: the name on the screen could be another
  Barrow's, and a photo of the six lawmen would have been called "Bonnie Parker". `cast.py` keeps people apart by first name and surname; a
  photo of two is named after both or not at all; a car, a posse, a hideout or a poster is nobody's face (`archive.face_of`, `pair_of`).
- *Who a sentence is about.* "Clyde slows down", "she was joking", "they live in the car": first names, nicknames, "he", "she" and "they" are
  followed through the script (`cast.Cast.about`). What is not certain stays empty.
- *Their own photos on their own lines.* A line about them with no picture of what it says gets one of their photos, each once, never two such
  lines close together, never somebody else's (`ArchiveFinder._the_people`).
- *The end stays at the end.* The car they were shot in, photographed in 2013, stood four years too early (`shows_their_end`, `ending_line`).
- *File names without spaces* ("RedCrownBarrowHideout1933") are read as words (`cast.unglued`), and the very place a line names need not look
  like the painter's idea of it (`its_own_name`). The graves of its people belong to a story.
- *Film posters* are actors, and *a road with yellow lines* is not 1934 (`STAGED_CATEGORY`, `MODERN_SEEN`). A tool photographed today is no
  tool of 1932 either (`_no_room_of_today`).
- *The middle of a longer name.* "Elizabeth Andrew Borden" is Lizzie, and she stood under "Andrew Borden comes home". A first name after another
  first name is somebody else's, and Elizabeth, Lizzie and Bessie are one name (`cast.says`, `GIVEN`, `FORMS`).
- *The place as it was then.* Of two photos of one house the one from the story's years goes first: the Borden house of 1892, not the one of
  2017 with a dustbin before it. A drawing of the court-room is nobody's portrait (`A_SCENE`).
- *Their photos take turns.* One photo of Clyde came three times while two others lay unused. The photo shown least comes next, a photo not
  seen yet before one that was, and two scans of one photo count as one (`same_shot`, measured on 150 photos).
- *The photo that tells the most.* "There she is, with a cigar in her mouth" gets the cigar photo (`tells_more`); of the photos of the car
  they died in, the one with the bullet holes (`the_car_itself`, `CAR_CLEARER`); at the end, their own graves and not a namesake's.
- *Where we meet him it is his own face* (`MEETS_FIRST`, `HIS_FACE_FIRST`), and nobody is seen before the story meets him. The two of them
  stand on the lines about both. The road of the ambush stands where the men wait beside it (`THE_SPOT`).
- *Actors stay out.* Promotional photos of the film of 1967 counted as Bonnie Parker herself (`STAGED`).
- To look at the choice again without the internet: `outputs/app_trial/bonnie/pool_check.py` on the pool a search left (50 seconds).

### Time and cost

Measured on this computer (RTX 5050 Laptop GPU), "fitness tips", 10 minutes
asked, colour backgrounds. It ran 8:41 at the old length estimate, which has
since been corrected from these measurements.

| Step | Time |
|---|---|
| Trends | 1 s |
| Claude plans the video | 33 s |
| Claude writes all 7 chapters at once | 11 s more |
| Voice (1,586 words; each chapter's edit runs alongside) | 3 min 9 s |
| Last chapter's edit, joining and mixing | about 25 s |
| **Total, niche to ready to upload** | **4 min 37 s, $0.38** |

The voice is the slow part (Kokoro on the CPU makes speech about 2.8x faster
than real time), so a 20-minute video takes about 9-10 minutes and about $0.70.
These times were measured on colour backgrounds, before footage became
required. Footage downloads alongside the voice: about 130 clips (around
1-1.5 GB) for 10 minutes on the first run, so the total depends on your
connection. Clips are kept in `outputs/autopilot/.footage-cache` (the oldest
are deleted above 4 GB). Pexels allows 200 searches an hour and Pixabay 100 a
minute; a 10-minute video uses about 60-90.

A long video runs in the same queue as shorts, one at a time. The file was
135 MB for 8:40 on colour backgrounds; with footage expect several times that.

### Before you post

The same checks as shorts apply: **check the facts** listed on the card, say
**Yes** to *altered or synthetic content* if unsure (the voice is AI), and
review the script. YouTube does not monetize mass-produced or repetitive
content: add your own angle, and do not post the same format over and over.

### Command line and API

```powershell
.\.venv\Scripts\python.exe .\autopilot.py "space facts" --long 15 --voice am_michael
.\.venv\Scripts\python.exe .\autopilot.py "space facts" --long 10 --no-subtitles
```

`POST /api/autopilot` with
`{"niche":"space facts","kind":"long","minutes":15,"voice":"af_heart","subtitles":true}`.
The run has `kind: "long"`, `minutes`, and one entry in `shorts` with
`chapters`, `seo` (the description includes the chapter timestamps),
`video_url`, `thumb_url`, `thumb_urls`, `thumbs` (each thumbnail's file, hook,
style and the chapter that pays it off), `captions_url` and `post_url`. Files
are served from `/autopilot/<id>/long1.mp4`, `thumb1.jpg` to `thumb3.jpg`,
`captions1.srt` and `post1.txt`; a short's cover from `/autopilot/<id>/cover1.jpg`.

## Pipeline upgrades: captions, audio, speed (26 November 2026)

Existing commands and `transcript.json` / `clips.json` schemas remain compatible.
The website source is unchanged. New keyword options on `pipeline.run` are
optional; the original four positional arguments still work.

Run the full pipeline with the new defaults explicitly:

```powershell
.\.venv\Scripts\python.exe .\pipeline.py 'https://www.youtube.com/watch?v=PHSsdHu2Er0' --top 5 --language en --model large-v3 --caption-style colorful --music on --sfx on --sfx-level low --force
```

Expected: download/cache messages, batched transcription with word timestamps,
highlight selection, audio planning, two concurrent render jobs, numbered MP4s,
and a final timing table for download/transcribe/highlights/render. `--force`
rebuilds the transcript; omit it to reuse the existing valid transcript.
Changing `--model` warns about a cached model mismatch but does not erase a cache.

To rerender only the current saved selection:

```powershell
.\.venv\Scripts\python.exe .\pipeline.py 'https://www.youtube.com/watch?v=PHSsdHu2Er0' --only-stage render --caption-style karaoke --music on --sfx on --sfx-level low
```

Standalone rendering has the same caption/audio switches and an optional
`--assets-dir PATH`. `classic` retains static white captions. `colorful` highlights
the current word, cycling yellow, green, cyan, orange and pink. `karaoke` sweeps
the active word and retains the completed words' colors within each phrase.
Groups contain up to three words and break at silence. Numbers, capitalized
name-like words and a small English/Telugu/Hindi emphasis list use coral and
90-pixel type, versus 80 pixels normally. This name rule is heuristic.
Black outlines, bold Nirmala UI and a 430-pixel bottom margin keep text above
the bottom 20%. UTF-8 ASS files remain saved beside each MP4.

Put your own licensed tracks in `assets/music/` and effects in `assets/sfx/`.
Use `whoosh_1.wav`, `pop_1.wav`, `ding_1.wav`, `impact_1.wav`,
`meme_laugh_1.wav` (more numbered variants are fine). WAV, MP3, M4A, AAC, OGG
and FLAC are accepted. Nothing is downloaded. Empty folders are safe and
produce explicit skip messages. Use `--music off --sfx off` for speech only.

Music is randomly chosen per clip, looped/trimmed, normalized quietly and ducked
with `sidechaincompress`. SFX levels low/medium/high use gains .12/.20/.30 after
normalization; effects are capped at 1.5 seconds with a fade. Speech is mixed
without automatic gain reduction by `amix`; a final limiter prevents clipping.
The sidechain responds to source audio energy, so existing background sound in
the source can also trigger ducking.

`sfx_plan.json` records clip-relative and source timestamps, trigger words,
categories, chosen paths, reasons, missing assets and mixed status. The local
Qwen model suggests accents by word index; only actual transcript timestamps
are used. There are normally 2–4 spaced events: a hook whoosh and meaningful
accents. Short/sparse clips can have fewer. Meme sounds require an LLM-classified
joke. If Ollama is unavailable during preparation, rules take over and the
reason is recorded; failure to confirm unloading after generation remains fatal.
Planning is serial before the two render workers, and its time is reported
separately in `render_report.json` and included in pipeline render time.

Choose another Whisper model (download once while online, then infer offline):

```powershell
.\.venv\Scripts\python.exe .\download_models.py --model medium
.\.venv\Scripts\python.exe .\transcribe.py .\downloads\PHSsdHu2Er0.mp4 --model medium --language en --output .\outputs\medium-transcript.json --force
```

Substitute `small` or `distil-large-v3` in both commands. Distil is English-only;
it defaults to English and rejects `--language te` or `hi`. Large-v3 remains the
default multilingual model. Batch size starts at 8 with `int8_float16`, reducing
to 4/2/1 on allocation failures; this is a budget strategy, not a guarantee that
other GPU workloads leave enough memory. `--beam-size` remains supported.

Run the automated checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe .\tests\smoke_upgrades.py
```

Expected: **100 tests, OK**. The smoke test uses generated tones and a mocked LLM
response, downloads nothing, and prints two `PASS` messages. It checks real
FFmpeg rendering/decoding, stereo AAC, looped music, ducking without speech gain
loss, category effects, and writes Telugu/Hindi preview PNGs and two six-second
1080×1920 clips to `outputs/upgrade-smoke/`. Test assets stay in that output
folder, leaving your `assets/` folders empty. Preview images were visually
checked for shaped Telugu/Hindi glyphs, word color and safe caption placement.

Measured on this machine using the same 90-second audio file and the same two
eight-second source ranges, with classic captions and music/SFX disabled:

| Stage | Before | After | Time reduction |
|---|---:|---:|---:|
| Transcription, including worker startup/exit | 61.745 s | 39.382 s | 36.2% |
| Two clips rendered, including verification | 45.506 s | 25.265 s | 44.5% |
| Combined measured work | 107.251 s | 64.647 s | 39.7% |

These are single-run local measurements, not a full-video speed guarantee.
Download and highlight selection were not changed or rebenchmarked. Baseline
and final JSON measurements are in `outputs/benchmarks/before/timings.json` and
`outputs/benchmarks/after/timings.json`; the fixture SHA-256 is saved in both.
The baseline used sequential unbatched beam-5 Whisper, 24 face samples and
sequential veryfast/CRF-20 rendering. The final run uses batched beam-1 Whisper,
8 samples, two workers and ultrafast/CRF-21. Segmentation/text can differ with
the decoding settings; this is not an accuracy benchmark. Ultrafast can produce
larger files at a given CRF. Creative effects and LLM planning add their own time.
The separate real-Ollama run of those two eight-second clips with karaoke,
generated test music and SFX took **70.03 s** inside the renderer, including
**45.65 s** for planning. One clip used validated LLM suggestions; the other
fell back to rules after two invalid word/number references, recorded in the
plan. This extra semantic work can outweigh the encoding speedup. Its artifacts
are in `outputs/benchmarks/creative/`; the generated tones are test fixtures,
not a suggested soundtrack.

To repeat the final benchmark without replacing baseline evidence:

```powershell
.\.venv\Scripts\python.exe .\benchmark_pipeline.py repeat
```

This uses the existing local `PHSsdHu2Er0` download/transcript and saves results
under `outputs/benchmarks/repeat/`. Its 90-second WAV fixture is reused.
On this machine NVENC initialization fails because FFmpeg requires API 13.1
and the installed driver exposes 13.0. Automatic libx264 fallback was exercised;
working NVENC is still selected automatically on a compatible installation.

Implementation references: [faster-whisper batched inference](https://github.com/SYSTRAN/faster-whisper#batched-transcription)
and [FFmpeg sidechaincompress](https://ffmpeg.org/ffmpeg-filters.html#sidechaincompress),
plus [Ollama structured output](https://ollama.com/blog/structured-outputs).

## The website (31 December 2026)

Open [Local Shorts](http://127.0.0.1:8000) while the app runs. The menu on the left has five pages:

| Page | What it is for |
| --- | --- |
| **Long videos** | Type a topic or a short prompt and press **Make my video**: a 10-20 minute video with chapters, thumbnails and the upload text. |
| **Shorts** | The same box for 1-3 new Shorts. Two more tabs cut a long video into clips (a link or a file) or find a video you may reuse. |
| **History** | Every finished video and set of clips, newest first, with a search box. Other versions of one video are folded under the best one. **Not finished** holds the stopped ones; a story that can go on has a button for it. |
| **SEO Studio** | Keywords, titles, tags and descriptions for any video. |
| **Settings** | What is set up and what is missing, the daily pick, your channel link, this week's plan and what was spent. |

**The topic box.** Leave it empty and the AI picks a topic for your niche. Type up to 300 characters and the video is about that: the first
part is the topic, the rest says how to tell it ("The keepers who vanished from the Flannan Isles, through the captain who found the door
closed"). The words of the topic also decide the style when Style is on Auto. A true story needs a Wikipedia article, because its facts come
from there: the app looks for it first (free, up to a minute), refuses a story its safety rules do not allow, and says why. Nothing is
spent on a refused topic. Each video is made once: a topic that was already made is refused too.

**Making and history are separate.** The two making pages show only what is at work now and what finished since you opened the page. A page
refresh keeps running work in view. Nothing is deleted when it moves to History. Clip sets made since 31 December 2026 keep their titles,
descriptions and scores (`job.json` beside the clips, never served); older ones list the videos and their titles.

## Stage 6: local website

FastAPI/Uvicorn are included in `requirements-setup.txt` and installed by
`setup.ps1`. For an existing stages 1–5 environment, install just the new packages:

```powershell
.\.tools\uv\uv.exe pip install --python .\.venv\Scripts\python.exe --cache-dir .\.tools\uv-cache 'fastapi>=0.115,<1' 'uvicorn>=0.30,<1' 'python-multipart>=0.0.34,<1' 'httpx>=0.27,<1'
```

Keep your project Ollama server running in its own terminal (see section 2).
From the project folder, start the website:

```powershell
Set-Location -LiteralPath 'C:\path\to\yt_shorts'
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

Expected terminal message: `Uvicorn running on http://127.0.0.1:8000`.
Open [Local Shorts](http://127.0.0.1:8000) in your browser. On **Shorts > From a long video**, paste a YouTube link
or upload a local video you own or have permission to process, choose
1–8 maximum clips, and click **Make Shorts**. The website accepts English videos
only: the audio is always transcribed as English, without language detection. The page checks every two seconds
and shows **Queued → Download → Transcribe → Highlights → Render → Done**.
Cached download/transcription stages may complete too quickly to see. The bar
counts completed stages; it does not estimate remaining time. Finished clips
have a vertical video player and a **Download** button. Fewer clips than the
requested maximum can pass the highlight filters. If none pass, usable scored
moments are offered as clearly marked drafts. Done always means at least one
playable/downloadable video was produced. Restart the app after updating the
Python files so its background server loads the changes.

You can add another job while one runs. One dedicated thread runs
`pipeline.run(url, top, language, callback)` at a time, with up to ten pending
jobs. The HTTP server stays responsive. A failed job names the failed stage
and its error, then the worker moves on to the next waiting job. Invalid links
and unsupported settings are rejected before queueing. Your existing pipeline
cache and stage outputs keep working as before; a submitted job reruns
highlights/render, and reuses saved download/transcript files.

Only use one server worker and omit `--reload` while processing videos. An OS
lock at `outputs/.website.lock` also prevents a second server worker from
starting. The pipeline's separate lock protects against concurrent CLI runs.
`python main.py` is an alternative launcher that always binds to
`127.0.0.1:8000` with one worker. No remote assets, login, or deployment services
are used by the page.

### Windows desktop app

`start_desktop.bat` opens the same Local Shorts interface in a standalone Edge
or Chrome app window. It starts the local server for that window and stops the
server when you close the app. Run `build_windows_app.bat` to create
`dist/LocalShorts.exe`; keep that executable inside this project folder tree so
it can use the existing local Python environment, models, and output folders.
This app uses the same local page and API as the browser version.

The waiting queue is held in memory. A page refresh keeps queued and running
jobs in view; restarting the app ends them. Finished clips stay on this PC and are
listed on the History page. Ctrl+C stops the server after the active job
finishes, and discards jobs that have not started. Keep the terminal open until
shutdown finishes.

The pipeline still writes `outputs/<video id>/clipN.mp4`. Each completed web
job also preserves its own files under `outputs/.web_jobs/<job id>/clipN.mp4`,
using hard links on supported filesystems, with copies as a fallback. Rerunning
the same video therefore does not change an earlier job's players or downloads.
These saved clips remain on disk across server restarts. Only job MP4s are
served; transcripts, reports, models, and arbitrary local paths are not exposed.

### Temporary sharing with VS Code Port Forwarding

The frontend and backend both use **127.0.0.1:8000**. Ollama uses
**127.0.0.1:11434** and must remain private. No deployment, domain purchase,
or paid hosting is needed. See [VS Code Port Forwarding](https://code.visualstudio.com/docs/debugtest/port-forwarding).

1. Keep Ollama running. In VS Code open **Ports** (Command Palette:
   **Ports: Focus on Ports View**) and choose **Forward a Port**, then `8000`.
   Complete GitHub authentication if requested.
2. Copy the HTTPS **Forwarded Address**. Stop the ordinary web server when no
   video job is active, then start the sharing server from this project folder:

   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start_share.ps1 -PublicUrl 'https://YOUR-TUNNEL-8000.REGION.devtunnels.ms'
   ```

3. Right-click port **8000** in Ports, choose **Port Visibility > Public**, and
   accept the public-port confirmation. Share its HTTPS address. A first-time
   visitor may see Microsoft's tunnel notice before continuing to the app.
4. Keep this computer awake, online, and VS Code, the sharing server, and Ollama
   running. To end access, right-click **8000 > Stop Forwarding Port**.
   If a new tunnel has a different URL, restart the sharing server with that URL.

Public means anyone with the URL can use the app and its shared workspace.
Only port 8000 is forwarded; never forward Ollama, databases, or an editor tunnel.
Sharing mode allows the exact configured tunnel hostname/origin, keeps the API
on the same origin, and sets secure SEO session cookies. It accounts for Dev
Tunnels' localhost header rewriting without trusting arbitrary proxy headers.
No wildcard CORS is enabled. The UI and processing features are unchanged.

Shared SEO projects/history and downloadable web-job copies live under
`outputs/.public_share/`, separate from the owner's ordinary SEO workspace and
previous downloadable jobs. Raw databases, source code, configuration files,
and transcripts have no public file-serving routes. Shared job responses omit
local filesystem paths and raw exception details; check the server's local log
for failures. Video processing still uses the existing local pipeline and cache.
To return to the ordinary local workspace, stop the sharing server and run
`python main.py` in a fresh terminal without `LOCAL_SHORTS_PUBLIC_ORIGIN` set.

Live checks are available in `tests/smoke_public_share.py` and
`tests/public_share_browser.cjs`. The smoke test creates/removes its own temporary
SEO project; `--video` uploads a supplied test video and starts real processing.

### HTTP API reference

- `POST /api/jobs`: JSON `{"url":"https://www.youtube.com/watch?v=VIDEO_ID","language":"en","top":5}`.
  Returns HTTP 202 with the job record and its `id`. `language` is optional and
  `en` is the only accepted value; other values return 422.
- `GET /api/jobs/<id>`: returns `status` (`queued`, `download`, `transcribe`,
  `highlights`, `render`, `done`, `error`), `message`, `queue_position`, elapsed
  time, completed stage count, stage timings, and `clips`. Each finished clip
  has `name`, `url`, and `download_url`. Failures include `error` and, for stage
  errors, `failed_stage` and the pipeline's `resume_command`.
- `GET /outputs/<job id>/clipN.mp4`: supports byte-range requests for seeking.
  Append `?download=true` to return an attachment.
- `GET /api/history`: `runs` (every autopilot run as a light row), `clips` (every finished set of clips) and `jobs` (clip jobs
  still at work). On this PC only.
- `POST /api/autopilot` takes an optional `topic` (3-300 characters), what the video should be about.
- Bad input returns 422 with a clear `detail`; a full queue returns 429;
  unknown jobs/clips return 404. Requests from a different web origin cannot
  submit GPU jobs.

Run API/queue tests without models, internet, or GPU work:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_web.py -v
```

These cover serial FIFO execution, responsiveness while a job is blocked,
queue limits, validation, failures followed by successful jobs, clip serving
and byte ranges, download headers, stable rerendered results, and the server
lock. For a manual test, submit an authorized video, add a second job while the
first is running, check its queued status, and play/download a completed clip.
Try a non-YouTube URL to check the inline validation message.

## Stage gates and planned architecture

| Stage | Deliverable | Gate |
|---|---|---|
| 1 | Setup and GPU diagnostics | Full `gpu_test.py` passes; inspect synthetic MP4 |
| 2 | `transcribe.py` | Owned sample → valid segments/words JSON; process exits |
| 3 | `highlights.py` | Requested 30–60 s clips; segment snapping; 20–90 s validation; overlap removal; malformed JSON handling |
| 4 | `render.py` | Vertical crop, captions, loudnorm, auto encoder on owned sample |
| 5 | `pipeline.py` | Saved stage artifacts and selective reruns; serial GPU stages |
| 6 | Local FastAPI website | One-job queue; YouTube link or uploaded video, status, playback, and download |
| 7 | Quality upgrades | Two-pass scoring, hooks, silence edits, tracking, caption style; rate 20 clips |
| 8 | Final documentation | Measured benchmarks, final architecture, four truthful resume bullets |

```mermaid
flowchart LR
    U[YouTube link or local video] --> V{Source type}
    V -->|YouTube| W[yt-dlp and FFmpeg download]
    V -->|Local file| X[Use the input video]
    W --> A
    X --> A
    A[Input video] --> B[Transcription process]
    B --> C[Transcript and word JSON]
    C --> D[Ollama highlight selection]
    D --> E[Highlight JSON]
    E --> F[Face crop and captions]
    C --> F
    F --> G[FFmpeg NVENC or libx264 clips]
    H[Local FastAPI link or upload and serial queue] --> V
    G --> H
```

This is the overall planned architecture; setup, downloading, transcription,
highlight selection, clip rendering, the sequential CLI pipeline, and the local
website are implemented.
Final benchmarks and resume claims will be written after the
corresponding stages are implemented and measured.

## Upstream references

- [PyTorch CUDA 12.8 installation commands](https://pytorch.org/get-started/previous-versions/)
- [CTranslate2 4.9.1 release, including Blackwell targets](https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.1)
- [faster-whisper Windows GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu)
- [uv managed Python](https://docs.astral.sh/uv/guides/install-python/)
- [FFmpeg Windows build providers](https://ffmpeg.org/download.html)
- [Ollama local-only mode and model unloading](https://docs.ollama.com/faq)
