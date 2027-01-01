# Where to look: the modules

A map of the code for somebody who opens it for the first time. Every file starts with a description of its own; this page
only says which file to open for what. The sizes are lines of code on 1 January 2027.

## The website and the runs

| File | Lines | What it is |
| --- | ---: | --- |
| `main.py` | 855 | The FastAPI app: the pages, the job queue for clips, the API. Opens on `127.0.0.1` only. |
| `autopilot.py` | 6,224 | From a topic to finished videos: one run, step by step, with its record (`run.json`), its cost and its notes. |
| `again.py` | 132 | A second version of a finished long video with better pictures, from the same script and voice, for free. |
| `history.py` | 930 | What the channel has made before, so no script and no story is made twice. |
| `desktop_app.py` | 188 | The website in a window of its own on Windows. |
| `static/index.html` | | The whole main page: plain HTML, CSS and JavaScript, no framework and no build step. |
| `static/seo.html`, `seo.css`, `seo.js` | | SEO Studio's page. |

## Choosing what to make

| File | Lines | What it is |
| --- | ---: | --- |
| `topicbank.py` | 2,680 | The idea list: topics, the Wikipedia article behind a true story, and the safety rules that refuse some stories. |
| `market/` | 4,700 | The market research: free Wikipedia feeds, YouTube "gap" scores, the channel's own results, the daily pick, and a ledger of the YouTube quota and Claude dollars. |
| `discover.py` | 499 | What is trending in a niche, and which long video makes the best Shorts. |
| `genre.py` | 55 | Which kind of video a niche gets (explainer or fear story). |
| `potential.py` | 142 | The estimate of how well a finished video can do, 1 to 10, each part with its reason. |

## Writing

| File | Lines | What it is |
| --- | ---: | --- |
| `claude_ai.py` | 1,197 | Every call to Claude: which model does which step, prompt caching, the cost count and the hard limit per video. |
| `longform.py` | 4,072 | The long script: plan, chapters, fact check, title and description. |
| `scriptwriter.py` | 606 | Scripts for Shorts. |
| `judge.py` | 1,824 | A second model that judges and picks: the pitch, the opening, the finished script. It never writes. |
| `youtuber/story.py` | 2,111 | The storyteller: a true story told in time order through one person, scene by scene. |
| `youtuber/writer.py`, `ledger.py`, `repair.py`, `gate.py` | 1,379 | What the prompts get from the playbook, the open questions a script must answer, and repairs before the voice. |
| `youtuber/naturalness.py` | 2,001 | A free check of how natural a script sounds, 0 to 100. |
| `youtuber/feedback.py` | 1,298 | The learning loop: what earlier videos taught, fed back into the next script. |
| `fearcheck.py` | 569 | A free honesty and safety check for true crime and ghost stories. |

## Voice and sound

| File | Lines | What it is |
| --- | ---: | --- |
| `voice.py` | 1,634 | Narration on this PC: Kokoro and Chatterbox, pace, pauses. |
| `storyvoice.py` | 579 | The storyteller's voice: every line is heard back and recorded again when a word is wrong. |
| `melody.py` | 201 | The ups and downs of a voice inside a sentence, measured and widened when they are too flat. |
| `transcribe.py` | 335 | Speech to text with word times (faster-whisper). |
| `musicbank.py`, `sounds.py` | 1,934 | Music that no earlier video used, and sounds made on this computer. |
| `youtuber/soundstyle.py`, `scene_sound.py` | 1,492 | The sound of the edit: where music dips, what a place sounds like. |
| `audio_mix.py`, `sfx_plan.py` | 264 | Loudness, ducking and sound effects for clips. |

## Pictures

| File | Lines | What it is |
| --- | ---: | --- |
| `archive.py` | 7,857 | Real archive photos for a sentence, where they legally exist, each with its maker, licence and credit. |
| `cast.py`, `kinds.py`, `bookplates.py` | 852 | Who a sentence is about and whose photo a picture is; real pictures of the kind of thing a story names; pictures from old books. |
| `oldfilm.py`, `storyfilm.py` | 799 | Public-domain film, searchable shot by shot, and film of one story's own places. |
| `footage.py`, `mixer.py`, `director.py`, `fit.py` | 1,862 | Stock video, used only where a clip truly shows what is said. |
| `imagegen.py` | 1,723 | Painted pictures on the graphics card (SDXL), used as fill. |
| `hdphotos.py` | 97 | Small photos enlarged for the screen (Real-ESRGAN). |
| `thumbs.py` | 4,128 | Three thumbnails for every long video and a cover for every Short. |
| `youtuber/pictures.py`, `lookover.py`, `scene_look.py`, `places.py` | 1,725 | Which pictures may be shown, the app's own look at every real picture, how a story looks, where it happens. |

## The host

| File | Lines | What it is |
| --- | ---: | --- |
| `hostgen.py` | 217 | Films the host once, from one photograph (Wan 2.2). |
| `talkhost.py` | 532 | The host really speaking parts of a finished video. |
| `presenter.py` | 723 | The presenter and the studio edit around him. |
| `youtuber/host_plan.py` | 364 | When the host is on screen. |

## Editing

| File | Lines | What it is |
| --- | ---: | --- |
| `longedit.py` | 2,214 | A long video, edited chapter by chapter and joined. |
| `shortmaker.py` | 1,013 | A Short: captions, music, sound effects. |
| `youtuber/cutplan.py` | 1,935 | The cut planner: which picture stands when, and for how long. |
| `youtuber/moves.py`, `parallax.py` | 1,096 | Camera moves with a reason, and depth on a real still. |
| `youtuber/cards.py`, `cards_plan.py`, `cards_map.py`, `screen_text.py` | 3,202 | Title cards, maps and text on the picture. |
| `youtuber/edit_run.py`, `editstyle.py`, `budget.py` | 1,261 | One video's edit from start to end, with the rules of its genre. |
| `youtuber/editcheck.py`, `editscan.py` | 2,065 | The check of the finished file against the edit rules, and the measuring behind it. |
| `render.py`, `encoding.py`, `edit_timeline.py` | 766 | FFmpeg: vertical captioned clips, the encoder settings, one timeline for media and captions. |

## Shorts from a long video (the first pipeline)

| File | Lines | What it is |
| --- | ---: | --- |
| `pipeline.py` | 446 | Download, transcribe, pick, render: one command that can be resumed. |
| `download.py` | 214 | One YouTube video to a local file. |
| `highlights.py`, `ai_highlights.py` | 1,026 | Picking the moments: a local model (Ollama) or Claude. |
| `title_gen.py`, `caption_rules.py`, `caption_sync.py` | 297 | Titles and caption rules. |
| `evaluate.py`, `benchmark_pipeline.py` | 164 | Rating the chosen clips and timing the pipeline. |

## SEO Studio

| File | Lines | What it is |
| --- | ---: | --- |
| `seo/api.py`, `models.py` | 398 | The API of the studio and its request shapes. |
| `seo/generation.py`, `nlp.py`, `scoring.py` | 498 | Titles, tags and descriptions grounded in the script, and a score that explains itself. |
| `seo/store.py`, `providers.py` | 222 | Saved projects in SQLite, and optional outside data. |

## Setup and tools

| File | What it is |
| --- | --- |
| `setup.ps1`, `download_models.py`, `gpu_test.py` | Install, fetch the models once, test the hardware offline. |
| `config.py`, `local_runtime.py` | Settings, paths and the offline switches. |
| `tools/recheck.py` | Judges finished videos again with today's edit rules. |
| `tools/*_build.py`, `tools/photo_library_museum.py` | Build the libraries a video draws on: music, old film, sounds, photos. |
| `tools/chatterbox_bridge.py`, `tools/hear_lines.py` | Small programs of their own for the voice, so the graphics memory is free when they end. |
| `tools/train/` | An experiment: fine-tuning a small style rewriter with QLoRA on 8 GB. |
| `tools/voice_sample/` | Turns a recording into the app's voice sample. |

## The rules the code follows

| File | What it is |
| --- | --- |
| `youtuber/BIBLE.md` | How a video is written. |
| `youtuber/EDIT_STYLE.md`, `edit_style.json` | How a video is edited: the rules and their numbers. |
| `youtuber/EDIT_HOOKS.md` | Which part of the code carries out which rule. |
| `docs/STORY_PROMPT.md` | The five steps a told story is written by. |
| `docs/SEO_STUDIO.md` | SEO Studio: setup, API, scoring and limits. |

## Tests

`tests/` holds one file per part, over 130 files in all. They run offline with stand-ins for Claude, the network and the graphics
card:

    .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_potential.py"
