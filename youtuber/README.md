# youtuber: the playbook that makes the scripts sound like a YouTuber

Claude's weights cannot be trained by a customer, so "training" here means five things around it: researched rules, original
examples, a writing structure, a free local checker, and a loop that learns from this channel's own videos.

**The app does not use it yet.** Apply `INTEGRATION.md` first. Until then only the checker and the learning loop can be run
by hand.

## Files

| File | What it is |
|---|---|
| `BIBLE.md` | the research, with sources: hooks, retention, voice, endings, Shorts |
| `prompt_core.md` | the short rules Claude reads. It states moves, never sample lines: a line written here turns up in every video |
| `genres.json` | 13 genres, 4 of them fear: a card for the prompt and thresholds for the checker |
| `examples/*.json` | invented examples. Shown for rhythm; the checker blocks copying them |
| `writer.py`, `ledger.py`, `gate.py` | what a video gets, open questions per chapter, the voice gate |
| `naturalness.py` | the free checker (0-100, 70 passes) |
| `feedback.py` | the learning loop |
| `ARCHITECTURE.md`, `INTEGRATION.md`, `wiring.patch` | how it fits together, and the patch for the app |

`EDIT_STYLE.md`, `EDIT_HOOKS.md` and `edit_style.json` belong to the video-editing work, not to this.

## Check a script

```powershell
.venv\Scripts\python.exe -c "from youtuber import naturalness as n; t=n.from_srt(r'outputs\autopilot\RUN_ID\captions1.srt'); print(n.summary_line(n.check(t,'unsolved_mystery','long')))"
```

## Feed in the channel's results

The loop learns from three sources and uses whichever exist:

1. **YouTube Studio CSV (best).** Studio > Analytics > Advanced mode > Export current view > CSV. Put "Table data.csv" in
   `youtuber/data/studio/`. After it is read it moves to `studio/imported/` and is deleted after 30 days.
2. **Retention typed into the app** (intro, 60 s and 120 s) and the upload links the app already keeps.
3. **Public view counts**, only with `--api`. Needs `YOUTUBE_API_KEY` in `.env`; 1 quota unit per 50 videos.

```powershell
.venv\Scripts\python.exe -m youtuber.feedback
.venv\Scripts\python.exe -m youtuber.feedback --csv "C:\path\Table data.csv"
.venv\Scripts\python.exe -m youtuber.feedback --api
.venv\Scripts\python.exe -m youtuber.feedback --prompt fear
```

The last one prints the lessons the next script would get. Run the loop once a week. `lessons.json` is empty today because
no video has results yet; a lesson needs at least 3 videos on each side of a comparison. Lessons are fixed sentences with
numbers, so titles and comments never reach the prompt.

## Refresh the research

- **Market numbers** are in `data/market_study.json` (YouTube Data API, 2026-12-21, 1,096 quota units). There is no refresh
  script. To redo it, repeat the queries listed under `meta.queries`, keep the same keys, then run the tests. Use
  the API only: no transcripts and no creator's lines.
- **Rules:** put the finding and its source in `BIBLE.md`, then change the rule in `prompt_core.md`, and raise its version.
  The core has a size limit that a test enforces, so cut something for every addition.
- **Examples:** add original, invented items to `examples/`. The tests reject real cases that are not sourced, repeated
  wording, claimed research ("I read the files") and tics.
- **Checker:** after changing `naturalness.py`, run the calibration test. It fails if good scripts start failing.

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_youtuber_*.py"
```
