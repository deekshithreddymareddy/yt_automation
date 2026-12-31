# Status (23 December 2026)

## Read this first

Long fear videos (murder mysteries, ghost stories, disappearances) are now written as **told stories**, by your five steps in
`docs/STORY_PROMPT.md`. No real Claude request and no real video has been made with it yet: it was only tried with stand-ins.
Watch the first one all the way through before you post it.

**What is on**

- Your five steps: facts, plan, scenes one by one, human pass. One person's story, no chapter cards, no "subscribe" in the talk.
- The voice is `am_shadow`, with real silences where the story asks for one. Music runs from start to end, under the voice.
- At least 70% of the picture time must be real photos, documents or footage. A video under that says "Do not upload it yet".
- No masked host in a told story, and nobody's lips moving to a voice.
- At most $2 of Claude for one video. A 10-minute story should cost about $1.75.
- YouTube's "altered content" answer stays **Yes**.

**How to approve a plan**

1. Start a long fear video as always (Autopilot, long video, 10 minutes, fear). After about 25 cents it stops, and its status
   is `waiting`.
2. Open that video's card on the Autopilot page. You see the person we follow, the opening, every scene, what is held back,
   what was left out, and the last detail.
3. Press one button:
   - **Approve: write the story**. The rest is made without you.
   - **Ask for changes**. Write what you want first, in plain words. About 11 cents each time, 3 times at most.
   - **Drop this story**. The idea goes back in the list. The 25 cents are gone.
4. Nothing is spent while a plan waits, and it still waits after a restart. When 3 plans are waiting, the automatic runs stop
   until you answer one.
5. If a story stops with an error, press **Go on with this story**. What was already paid for is kept.

**Where your voice sample goes**

`youtuber/data/voice_sample.txt`: 200-300 words of you telling any true story to a friend. You can write it in Notepad, or
record yourself and let the tool write it down: `tools/voice_sample/README.md` has the one command. It changes how the script is
worded, not the voice you hear. It stays out of git, but the text itself is sent to Claude with every story. Without it,
stories still work and a note says it is missing.

**How to switch story mode off**

Put `STORY_MODE=0` on its own line in `.env` and start the app again: long fear videos are written the older way. To keep story
mode but not be asked about plans, use `STORY_APPROVAL=0`. More switches are further down.

**The search for real photos is slow on purpose**

Wikimedia asks programs without contact details to go slowly, so the search for a told story may take up to 10 minutes. It runs
while the voice is made. If you put a link to your channel in `.env` (`WIKI_CONTACT=https://www.youtube.com/@yourchannel`), it goes about
three times faster. Only the link is sent. An e-mail address there is never sent by the photo search.

## The playbook and the new edit (22 December 2026)

The script brain (`wiring.patch`) and the new edit (`edit_wiring.patch`) are both in the app, for fear stories. This is what
was found in the files that evening, while others were still changing them. No paid video has been made with it yet.

### Its parts

| Part | Where | For |
|---|---|---|
| YouTuber playbook in the plan and every chapter request (structure, hooks, signposts, examples) | `youtuber/writer.py`, `longform.py` | fear long videos; Shorts too |
| The judge scores "spoken like a YouTuber" | `judge.py` | fear, long and Shorts |
| Voice check: contractions and plain words before the judge, one small repair request before the fact check, notes for what is left | `youtuber/gate.py`, `autopilot.py` | fear long videos |
| Script repair, before the fact check: a sentence said twice, and a line of chapter 2 that only retells chapter 1, are taken out for free; one small request (its room is kept like the fact check's) repairs the chapters that still repeat, tell the ending early or read like a documentary | `youtuber/repair.py`, `autopilot.py`, `judge.py` | fear long videos |
| Edit plan: cuts, cards, host moments, camera moves, no picture twice | `youtuber/edit_run.py` | fear, long, presenter look |
| Map cards, with places from the story's own Wikipedia article | `youtuber/places.py`, `cards_map.py` | the same |
| Sound: pauses, room tone, accents, music dips | `youtuber/soundstyle.py` | the same |
| Edit check after the render: `edit-check1.txt`, the worst points also in the run's notes | `youtuber/editcheck.py` | the same |

Explainers are written and cut exactly as before; only the 70% rule below is checked for them too. The voice is Kokoro `am_shadow`. The altered-content note stays YES.

## Story mode: how long story videos are written now (23 December 2026)

Long fear videos are written by the owner's five steps (`docs/STORY_PROMPT.md`), in `youtuber/story.py`. Where that prompt and
the older playbook disagree, the prompt wins. No real Claude request has been made with it yet: everything below was tried with
stand-ins.

1. **Setup.** The owner's Step 1, word for word, goes with every writing request, with the voice sample when
   `youtuber/data/voice_sample.txt` exists (200-300 words of the owner telling any story). Without it a note says so.
2. **Facts.** One fact sheet from the case file, six parts, each line SURE or DISPUTED. A line with a name, number, date or quote
   that the sources do not hold is dropped by code.
3. **Plan.** One person, 6-8 scenes in time order, what is held back, the last detail. Code checks it, and asks once more if a
   check fails. **Then the run stops and waits.** The website shows the plan with "Approve", "Ask for changes" (at most 3, fewer
   when the money would not reach) and "Drop this story". Nothing is spent while it waits, other videos go on being made, and it
   still waits after a restart. The status is `waiting`; the paid answers are in the run's `story.json`.
4. **Scenes.** One request for each scene, in order, with the fact sheet, the plan and the last three sentences.
5. **Human pass**, then free checks: the Never list, a line said twice, a third short sentence in a row, two sentences that start
   with the same word, names, dates and numbers against the fact sheet, the last detail told early, at most four `[pause]`. One
   small repair request; what is still wrong after it is in the run's notes.

After that come the title and description, the fact check, and one picture for every spoken line. A wrong line gets the fact
check's own correction, or is taken out. A story that stops or fails keeps what was paid for: "Go on with this story" on the
website takes it up from its last finished step.

Off for a told story: title cards, spoken chapter titles, the subscribe line, "remember that", the judge's playbook scores, the
opening contest, the voice check and the script repair (they reward the things the prompt forbids). Chapters are only in the
description.

How a told story looks: both long looks (presenter and footage) use the same story edit, without the host. Each scene keeps
the pictures of its own place and time. A picture stays about as long as its sentence, and a long one gets a closer look at the
same photo. A map comes only when the words say that he goes somewhere. The picture stands still in the silences. The
description says that photographs of the places are modern unless a date is given. A legend's video shows places only, never a real
person's face. Shorts, explainers and `STORY_MODE=0` are made as before.

What a 10-minute story costs (the app's own router and prices, a pretend Claude, `tests/test_story_cost.py`):

| Step | Model | About |
|---|---|---|
| Fact sheet | Opus | $0.13 |
| Plan | Opus | $0.11 (each change the same again) |
| 7 scenes | Fable | $0.69 |
| Human pass | Fable | $0.27 |
| Repair | Opus | $0.06 |
| Title, description, thumbnail words | Fable | $0.23 |
| Fact check | Opus | $0.10 |
| Pictures | Opus | $0.16 |
| **All** | | **$1.75 of $2.00** |

With longer answers or changed plans the last scenes and the title go to Opus, so the fact check always has its room. A 15 or 20-minute
story is written mostly by Opus for the same reason, so 10 minutes is the best length. The footage look can spend a little more on choosing clips; the same cap holds for it.

## Switching parts off

Close the app first, set the variable in the same window, then start the app again. PowerShell: `$env:EDIT_STYLE = "0"`.

| Set | Effect |
|---|---|
| `STORY_MODE=0` | Long fear videos are written the older way (playbook, judge, repair). Works in `.env`. |
| `STORY_APPROVAL=0` | A story plan is not shown first: the run goes on alone, and a note says so. Works in `.env`. |
| `STORY_HOST=ends` | The masked host speaks the first and the last sentence of a told story. He is left out by default. Works in `.env`. |
| `EDIT_STYLE=0` | The whole new edit off: maps, cards, new cuts, new sound, edit check. Works in `.env`. |
| `MUSIC_BANK=0` | Music made by the app instead of the music library. Not read from `.env`. |
| `FEAR_HOST_FROM_START=1` | The host is also in the opening seconds (off by default). Works in `.env`. |
| `CLAUDE_RUN_BUDGET`, `CLAUDE_RUN_HARD_CAP` | Dollars for one long video: 1.50 aimed at, 2.00 the limit. Only an answer that uses every token it is allowed, asked for right at the limit, can end above it: by about $0.06 at most. Work in `.env`. |
| `CLAUDE_ROUTES=off` | One Claude model for every step. Works in `.env`. |
| `"subtitles": false` in the request | No words burned into the picture |

The playbook has no switch of its own. If a part breaks during a run it is skipped, the older way is used, and the video is
still finished. The files from before the wiring are in the session's scratch folder, `combine/backup/`; copy them somewhere
safe if you may want them, because that folder can be emptied.

## Known limits

- Make 10 minutes. In a longer told story Opus writes most scenes, not Fable, because of the $2.00 limit.
- The length of a told story is planned from an estimate of how fast the voice speaks (`longform.FEAR_PRESENTER_WPM`). If the first real
  video comes out much shorter or longer than you asked for, measure it and change that number.
- A told story is mostly still photos, with slow moves and closer looks. Some are small, soft or modern. The app looks at the
  words with a photo for that, not at the photo itself: check it yourself.
- The safety check on photos (bodies, wounds) was made stricter on 23 December, and has not been measured on real photos again.
- A case with few free photos still makes a mostly painted video. It is then marked "do not post" (see "Real pictures:
  the 70% rule" below), and the app now steers away from such cases before it pays for a script.
- No map when the case has no Wikipedia article, when Wikipedia does not answer within a minute, or when a place is unsure.
  Look at the first map before posting.
- (Older way only) The host has 7 clips. He repeats in a long video.
- The footage look has the new edit only for a told story, and explainers do not have it. A Short gets only the stock-clip check.
- About a third of the shots can show a picture a little before its sentence begins. The edit check counts them (X11).
- The fact check corrects a wrong line itself when it can. What it could not correct is in the run's notes.

## Real pictures: the 70% rule

The rule: in every long video at least 70% of the picture time is real photos, real documents or real footage. AI
pictures are only the fill. One number sets it everywhere: `archive.REAL_TARGET` (0.70).

What the app does:

1. **Before the script is paid for** it counts the free pictures of the story (`archive.photo_supply`: the story's own
   Wikimedia Commons categories and the pictures in its Wikipedia article). At most 3 ideas are looked at, 30 seconds in
   all, and a count is kept with the idea for 30 days, so it is not asked twice. An idea with 25 or more pictures is
   preferred. An idea with fewer than 8 is passed over, unless all of them are like that: then the best one is made and
   a note says so. The market brain does the same when it decides, and `autopilot.py` does it when it takes the next
   idea of a niche's list. A case you chose yourself (`topic_id`) is never passed over: it only gets a note. If the
   count cannot be made (no network, a busy archive) nothing changes. Shorts are not touched.
2. **The script** is asked to show the story's real places, buildings and objects by their real names, so a real
   photograph can be found for more lines (one sentence in the picture rules, about 100 tokens a chapter).
3. **Before anything is rendered** the app counts how much of the speaking time has a real picture. The archive
   search fills the lines its story's own pictures left open (inside `plan_video`). If the plan is still under 70%
   and something in the search failed (a busy archive), it gets one more pass in what is left of its time, once.
   Then each chapter planned under 75% (the rule and a little over, because the measure is taken in seconds on
   screen) gets one more round, once: a stock clip that was found but not tried, a stock search of the parts not
   searched yet, then a real photo from nearby a second time where it fits. Every check a clip or photo had to
   pass before, it still has to pass. The chapter rounds are limited to 2 minutes for the whole video and 6 tries
   a chapter. A rehearsal gets no extra round.
4. **After the video** the real share is measured on what was shown: `visuals.real_of_pictures`, `visuals.real_target`
   and `visuals.real_enough` in `run.json` (beside the older `ai_of_pictures`). The edit check fails K37 above 30% AI
   pictures (it was 45%), and K15 warns at the same number (it was 33%).

What you see when a video falls short. The video is still finished, because its script is paid for, and its status is
still `ready`. But:

- the last message reads "Your 10:12 video is made, but only 58% of its picture time is real (the rule is 70%). Do not
  upload it yet.",
- the first note reads "Only 58% real pictures (the rule is 70%): do not post before adding real pictures.",
- `post1.txt` begins with "DO NOT UPLOAD YET: only 58% real pictures (the rule is 70%). Add real pictures first.",
- `run.json` has `"needs_review": true` on the video and `real_gate` (what was planned and what the extra rounds added),
- the market brain's posting order says "Do not post yet: too few real pictures (the 70% rule)".

To repair such a video, add real pictures by hand: a list of checked matches given as `plan['real_matches']` is used
as it is (`archive.ArchiveFinder.ready_matches`).

A told story gets more: when its own pictures run out, the search also tries other photos of the same island, coast or region
(never another lighthouse passed off as this one), and then Pixabay's free photos if `PIXABAY_API_KEY` is set. Those stock photos
count as real, and `run.json` counts them (`visuals.stock_photos`).

`edit_style.json` still holds the old 0.333 and 0.45, but the edit check no longer reads them for K15 and K37.

## When a run fails

The finished script is kept in the run's folder (`script1.json`). Start the same video again (same niche, length, look and
genre) within 7 days and it is used, at most twice, without paying Claude for it again. It is deleted when the video is ready.

## Start one real 10-minute fear video

This spends Claude money, up to $2.00, and needs the internet and the graphics card.

1. Port 8000 is shared with the "aurum" program: close that first. In the `yt_shorts` folder run
   `.venv\Scripts\python.exe main.py`. The app is at http://127.0.0.1:8000.
2. Start the video. In the browser: Autopilot, long video, 10 minutes, presenter, fear. Or in PowerShell:

```powershell
$body = '{"niche":"unsolved mysteries","kind":"long","minutes":10,"look":"presenter","voice":"am_shadow","genre":"fear","subtitles":true}'
$run = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/autopilot -ContentType application/json -Body $body
$run.id
```

   The route is `POST /api/autopilot`. Leave nothing out: without `kind`, `look`, `voice` and `genre` it makes a Short
   with another voice. `minutes` is 10, 15 or 20. An unknown field is refused.
3. To choose the case yourself, first `POST /api/topics/add` with
   `{"niche":"unsolved mysteries","topic":"<the case>","wikipedia":"<its article's title>","genre":"fear"}`, then add
   `"topic_id":"<idea.id from the answer>"` to the body above, with the same `niche`.
4. Follow it with `GET /api/autopilot/<id>` until `status` is `ready` or `error`. One video is made at a time.
5. The files are in `outputs/autopilot/<id>/`: `long1.mp4`, `thumb1.jpg` to `thumb3.jpg`, `post1.txt` (title, description,
   tags), `credits.txt`, `captions1.srt`, `edit-check1.txt`.
6. Before posting: read the run's notes and `edit-check1.txt`, watch the whole video, check every claim that is noted.
   In YouTube set altered content to YES. Do not upload the `.srt` when the words are already in the picture.

## Rehearsal without spending

In the session's scratch folder, `combine/kit/`, with the app's `.venv` python:

- `suite.py 1`, `2`, `3`: a third of all tests each. Result in `result1.txt`, details in `suite1.log`.
- `rehearse.py`: a 3-minute fear video through the real path, with stand-ins for Claude, the painter, stock video and the
  archives. Then the edit check, a full decode, the loudness and a picture every 4 seconds (`result.txt`, `check.json`,
  `sheets/`). `--script-only` stops after the script.

Its two archive pictures belong to another story, its music is the app-made kind, and the graphics card and Wikipedia are
not used. So it tests that everything runs together, not how good a real video looks.
