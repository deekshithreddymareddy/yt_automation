# From a trained part to a model in Ollama

Needed: `train.py` ended with "The trained part is in ...\adapter". About 50 GB free on the disk and 10 GB of free memory (close the app and the browser). No graphics card.
Not run yet: steps 2 to 4 were written from the tools' own pages and options, on 23 Dec 2026.

Ollama no longer takes a trained part on its own (`ADAPTER` answers "LoRA adapters are no longer supported" in 0.40.24), so it is first put into the whole model.

In PowerShell, in the yt_shorts folder. For the small model, change the two names.

```powershell
$py = ".tools\train-venv\Scripts\python.exe"
$base = ".tools\train-models\Qwen2.5-7B-Instruct"
$work = ".tools\train-export"
```

## 1. Put the trained part into the model (makes 15 GB)

```powershell
& $py tools\train\merge.py $base .tools\train-runs\spoken-7b\adapter $work\merged
```

It must say `196 weights changed` for the 7B (28 layers with 7 parts each) and `252` for the small one (36 layers).

## 2. Get the converter, once (28 MB for the programs, 45 MB for the source)

Both from the same version of llama.cpp (b13642):

- [the programs, llama-b13642-bin-win-cpu-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b13642/llama-b13642-bin-win-cpu-x64.zip), unpack to `.tools\llama-bin`
- [the source, b13642.zip](https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13642.zip), unpack to `.tools\llama-src`

Do NOT run `pip install -r requirements.txt` from that source: it asks for another torch, without graphics card support, and would break the training environment.

## 3. Convert (15 GB) and make it small (4.7 GB)

```powershell
& $py .tools\llama-src\llama.cpp-b13642\convert_hf_to_gguf.py $work\merged --outfile $work\yt-story-16bit.gguf --outtype bf16
.tools\llama-bin\llama-quantize.exe $work\yt-story-16bit.gguf $work\yt-story.gguf Q4_K_M
```

Q4_K_M is the same squeeze the untrained `qwen2.5:7b` has, so the blind test compares like with like.

## 4. Give it to Ollama

The chat format must be exactly the one from training, so it is copied from the untrained model and only the first line is changed:

```powershell
$old = ollama show qwen2.5:7b --modelfile
$new = @("FROM ./yt-story.gguf") + ($old | Where-Object { $_ -notmatch '^(FROM |#.*(Modelfile generated|To build a new|FROM ))' }) + @("PARAMETER temperature 0.6", "PARAMETER num_ctx 4096")
[IO.File]::WriteAllLines("$PWD\$work\Modelfile", $new)
ollama create yt-story -f $work\Modelfile
ollama run yt-story "Say one sentence about a lamp."
```

(The small model has no untrained twin in Ollama here. Get one with `ollama pull qwen3:4b-instruct` and use that name above and in the blind test.)

If the answer is nonsense or never ends, the chat format is wrong: look at `$work\Modelfile`. It must have `<|im_start|>` and `<|im_end|>` in its TEMPLATE.

## 5. Blind test, then clean up

Run the blind test (README.md, step 6). After that these can go: `$work\merged`, `$work\yt-story-16bit.gguf` and `$work\yt-story.gguf` (Ollama keeps its own copy). To remove the model: `ollama rm yt-story`.
