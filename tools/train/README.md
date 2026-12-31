# Training our own small model to talk like a storyteller

Nothing here is switched on, installed or downloaded yet. The code was written and tested on 23 Dec 2026; the training itself has never run.

## What it does

Claude still finds the facts, plans and writes every scene. Then our model (Qwen 2.5 7B, running on this PC for free) says the
finished scene again the way a person says it out loud:

> IN: He returned to the house to get his mother. He did not find her. The car was gone.
>
> OUT: So he went back to the house to get his mom, and he didn't find her, and the car was gone.

(A made-up example.)

Code (`guard.py`) then compares the two. If one name, number, date, quote or "not" is lost, added or moved, the answer goes in the bin
and Claude's scene is used as it was.

## What it cannot do

- It cannot find facts, plan a story, or make a boring story good. It changes how sentences sound. Nothing more.
- It may turn out worse than Claude's own text. That is likely enough that there is a blind test, and the rule is: no clear win, leave it off.
- The guard does not understand meaning. It refuses any new content word, a lost or moved "not" (also "failed to", "hardly", "refused"), people in another
  order, a changed quote and a turned pair (open/closed, before/after). What it cannot see: the same words put together into another fact. Read the
  first scenes it lets through.
- The free transcripts are people talking about their own lives ("I ran home"). Our scenes are about other people ("he ran home"). The
  habits carry over, the match is not perfect. Your own stories, told about other people, are the best training there is.

## The files

| File | What for |
| --- | --- |
| `build_dataset.py` | cleans talk, cuts it into passages, makes the training rows |
| `train.py` | the training; can stop and go on |
| `merge.py`, `merge_and_export.md` | makes the result into a model Ollama can run |
| `blind_test.py` | you pick the better text without knowing which is which |
| `guard.py` | the fact guard |
| `job.py` | the instruction the model gets, and the two models allowed |

## Step 1: install, once (about 3.0 GB to download)

A new environment, so the app's own is not touched. In PowerShell, in the yt_shorts folder:

```powershell
# 1a. The environment, and torch for the graphics card (2.86 GB; may already be in the app's cache)
.tools\uv\uv.exe venv .tools\train-venv --python .venv\Scripts\python.exe
.tools\uv\uv.exe pip install --cache-dir .tools\uv-cache --python .tools\train-venv\Scripts\python.exe torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
# 1b. The rest (about 100 MB)
.tools\uv\uv.exe pip install --cache-dir .tools\uv-cache --python .tools\train-venv\Scripts\python.exe -r tools\train\requirements.txt
```

| Package | Version | Download |
| --- | --- | --- |
| torch | 2.9.1+cu128 | 2862 MB |
| bitsandbytes | 0.51.0 | 44 MB |
| transformers | 5.27.1 | 14 MB |
| numpy | 2.4.6 | 13 MB |
| peft, accelerate | 0.22.0, 1.16.0 | 1.3 MB |
| about 40 small ones they need | | about 28 MB |

Do 1a before 1b, and keep them apart: the torch on the normal package site has no graphics card support on Windows.

## Step 2: download the model, once (15.2 GB)

```powershell
.tools\train-venv\Scripts\hf.exe download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir .tools\train-models\Qwen2.5-7B-Instruct
```

The copy in Ollama cannot be trained: it is squeezed to 4 bits for running only. If the 7B turns out too big or too slow, the smaller one is
`Qwen/Qwen3-4B-Instruct-2507` (8.1 GB, `--revision cdbee75f17c01a7cc42f958dc650907174af0554`, folder `Qwen3-4B-Instruct-2507`, then `--model small`).

Keep 60 GB free on the disk: the export makes big files you delete afterwards.

## Step 3: the words to learn from

```powershell
.venv\Scripts\python.exe tools\train\build_dataset.py --add-owner C:\path\to\my-stories    # one .txt per story, your exact words
.venv\Scripts\python.exe tools\train\build_dataset.py --get-charlotte                      # 93 free transcripts, reads about 12 MB
.venv\Scripts\python.exe tools\train\build_dataset.py --show 20                            # builds, and prints 20 rows to read
```

`--add-owner` also takes the folder that `tools\voice_sample` makes when it cuts your recordings (`models\voice_training`).

`--add-owner` asks for a typed yes that the words are a person's own and not an AI's, keeps that answer with its date in `source.json`, and stops when a text
is a script this app made.

Read the rows. A bad one: put its id in `.tools\train-data\sources\<source>\skip.txt` and build again.

**How much?** These are estimates, not measurements:
- 30 minutes of you telling stories is about 4,500 words, about 40 rows. Enough to try the machinery.
- 60 to 90 minutes (about 80 to 120 rows) with the Charlotte rows is a fair first test.
- 3 hours or more is where a clear change of voice becomes likely.

Tell stories about OTHER people, to a real friend if you can, without reading from paper. Type out (or let Whisper write out) your exact words
and fix only what Whisper heard wrong. Do not let an AI improve the text: then it is no longer your talk.

### Which talk may be used

| Source | May we earn money with it? | How close to a story told to a friend | About how much |
| --- | --- | --- | --- |
| **Your own recordings** | Yes, they are yours | The best there is | as much as you record |
| **Charlotte Narratives** (Open American National Corpus) | Probably. The download page says "freely available for download and use for research and development, including commercial development" ([page](https://anc.org/data/oanc/download/)); the licence itself has conditions of its own (below), and one of them is open | Very close: people asked to tell a story by someone they know | 93 people, 198,295 words with the interviewers ([page](https://anc.org/data/oanc/contents/)) |
| **Switchboard**, same corpus | Same licence | Low: strangers on the phone about a set topic | 3,019,477 words |
| **National Park Service** oral histories | Check each one: "Copyright to most interviews has been transferred to the NPS", but "some materials may be restricted" ([page](https://www.nps.gov/articles/000/guide-to-the-national-park-service-oral-history-collection.htm)); NPS-made material is "generally considered in the public domain" ([page](https://www.nps.gov/aboutus/disclaimer.htm)) | Medium: work memories, long answers | hundreds of interviews (not counted) |
| **NASA** oral histories | Unclear. NASA content is "generally not subject to copyright", but for an identifiable person "permission should be obtained from the person" for commercial use ([page](https://www.nasa.gov/nasa-brand-center/images-and-media/)). No page found that clears the transcripts | Medium: careful, technical | very large (not counted) |
| **Coast Guard** oral histories | Reported as public domain, but some transcripts ask you to write first. Their site refused our check, so this is not confirmed | Medium to good: rescues, told in order | not counted |
| **Library of Congress, Veterans History Project** | **No**, not without asking each person: interviewees and interviewers keep their copyright | Good | |
| **Santa Barbara Corpus** (CC BY-ND), **CANDOR** (non-commercial), **Spoken BNC** (registration) | **No** | Good | |
| **YouTube transcripts, other creators, text written by Claude or another AI** | **No** | | |

The Charlotte licence (a copy is saved next to the texts) has conditions. Keep the licence file with the texts. As we read its section 2c,
changed copies may not be distributed or reproduced. Our training rows are made from changed text, so they stay on this PC, and whether making them is
allowed at all is a question to ask ANC before you train; your own recordings have no such question. `--get-charlotte` asks for a typed yes to the licence. Erase the texts when the project is over. You also promise to cover ANC's costs if your use causes a claim. If the tool is ever sold
with a trained model inside, ask a lawyer first; that question is open for every speech collection. The speakers' names are in some texts, and the
builder leaves out passages where someone says their own name.

**Why no Claude text as a target.** Anthropic's [commercial terms](https://www.anthropic.com/legal/commercial-terms) (D.4) forbid using the service
"to train competing AI models". Its [help page](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) lists as prohibited
"Models designed for open-ended text generation" and "Using Outputs as training targets for models". So Claude's scenes only ever go INTO the
finished model, never into its training, and the plain side of a training row is made by rules in code, not by Claude.

## Step 4: train

```powershell
ollama stop qwen2.5:7b                                                      # and close the app and the browser: free the graphics card
.tools\train-venv\Scripts\python.exe tools\train\train.py --check           # says what is missing
.tools\train-venv\Scripts\python.exe tools\train\train.py --probe           # 3 steps: does it fit, how many hours will it take?
.tools\train-venv\Scripts\python.exe tools\train\train.py --stop-at 07:00
```

Plug the laptop in and turn sleep off. Stop with Ctrl+C or an empty file named `STOP` in `.tools\train-runs\spoken-7b`; the same command goes on from the last
save (every 20 steps). It stops by itself when it no longer gets better on people it has never heard.

**Will it fit in 8 GB?** Unsloth's table gives 5 GB as the "absolute minimum" for a 7B in 4 bits and 3.5 GB for a 3B
([page](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements)). Our own sum for the 7B with these settings (batch 1, rows up to 896 tokens, which is about 300 words
in and 300 out) is 6 to 6.5 GB. That is arithmetic, not a measurement; `--probe` measures it. If it says out of memory: `--rank 8`, then `--max-len 640`, then `--model small`.
Hours per run: unknown until `--probe` has run on this card.

## Step 5: make it a model Ollama can run

See `merge_and_export.md`.

## Step 6: the blind test

```powershell
.venv\Scripts\python.exe tools\train\blind_test.py make --scenes C:\path\to\scenes --trained yt-story
.venv\Scripts\python.exe tools\train\blind_test.py count C:\path\to\answers.json
```

Use 20 scenes from new scripts. The page mixes two questions: trained against untrained, and trained against no rewrite at all. Only a clear win against "no
rewrite" is a reason to switch it on.

## Known traps (with sources)

- **Qwen2.5-3B may not earn money.** Its [licence](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) is "for non-commercial purposes only". The 7B and Qwen3-4B are Apache 2.0.
- **Qwen3.5-4B is newer but not for this.** Unsloth: "It is not recommended to do QLoRA (4-bit) training on the Qwen3.5 models" ([page](https://unsloth.ai/docs/models/qwen3.5/fine-tune)); without 4 bits it needs about 10 GB.
- **bitsandbytes on Windows works with this card.** Its [table](https://huggingface.co/docs/bitsandbytes/main/en/installation) lists Windows, CUDA 12.8, sm120 (this card), and the 0.51.0 Windows file holds the cuda128 library.
- **Ollama refuses LoRA adapters.** The installed version (0.40.24) answers "LoRA adapters are no longer supported" ([source](https://github.com/ollama/ollama/blob/v0.40.24/server/create.go)). Older guides that use `ADAPTER` are out of date. The model has to be merged.
- **peft's usual preparation step makes 16-bit weights 32-bit** ([source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/other.py)). On this model that is about 2.2 GB more, so `train.py` does its own.
- **"Paged" optimizers**: on Windows "fine-grained movement of the managed data to GPU on-demand is not supported" ([NVIDIA](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html)). `train.py` uses the normal 8-bit one.
- **Unsloth** would also run on native Windows and is often faster (their claim). It is not used: it wants many more packages and an older transformers (5.18 or lower), and plain peft is easier to repair.
- **trl and datasets** are not needed. The training loop here uses only transformers, and the tests run it on a toy model.
