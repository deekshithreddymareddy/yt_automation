# Changelog

How Local Shorts grew, newest first.

The project was built on one PC from 24 November 2026 and was kept without version control until 31 December 2026, when it
was put on GitHub in one commit. The entries before that day are taken from the dated notes in [README.md](README.md) and
in [youtuber/STATUS.md](youtuber/STATUS.md), and from the dates of the files. From 1 January 2027 every change is its own commit.

## January 2027

### 1 January
- **A picture that stays far too long now fails the edit check.** A finished video had opened on one picture for 66 seconds
  and was still called ready, because every pacing rule only warned.
- **A video with faults in its edit is no longer shown as Ready.** The page and History say "Needs a fix" and how many
  things to put right.
- **The view potential sees a stuck opening.** The length of the longest opening picture was read from the wrong place and
  never reached the score.
- `tools/recheck.py` judges finished videos again with today's rules.
- README: a new opening (what the app is, a diagram, the technology, screenshots). Two patch files that were applied long
  ago were removed.
- **GitHub tests every push.** Three jobs: the tests that need no models, the tests that need FFmpeg, and a check for
  unused and unknown names (`.github/workflows/tests.yml`, `scripts/run_tests.py`). It found two tests that passed only
  on this PC; both are fixed.
- **Website.** No other site can show the app inside a frame. An upload through a shared link may be 4 GB at most and is
  refused before it is kept; an upload the disk has no room for is refused too. Every page has its own title and a skip
  link for the keyboard.
- **Captions.** Curly quotes, dashes and accents no longer hide a word from the emphasis rule.
- New: `SECURITY.md`, `docs/MODULES.md` (a map of the code), tests for the desktop launcher, `.env.example` in step
  with the code.
- **A kind of story is not a story.** "horror crime" was typed as a topic, found the Wikipedia article "Horror fiction"
  and was told as a true story. An article about a genre, a type or a list is now refused before anything is spent, and
  the page says to name the person, place or case.
- **The right article for a topic.** The Wikipedia article whose whole title is in the topic is taken before one that only
  shares a word with it ("The Green Man of Pennsylvania" had found Shields Green, another man). An idea the app picks by
  itself accepts nothing less. A refused topic that already waited in the list is refused with its real reason.
- **The page says when the Style does not fit the topic.** Style is remembered from visit to visit, and an old "Explainer"
  turned a true story into an explainer without a word.
- **A story run looks for a source before it gives up.** With no topic typed, the app picked an idea that had no Wikipedia
  article and stopped, twice. Such an idea is now checked first and, when it has no source, put aside for the next one.
- **No answer is cut short by the app.** A story plan stopped at 16,000 tokens ("cut off at max_tokens"), was paid for
  and thrown away. Every request is now sent with all its model can write; the spending cap still decides whether a
  request may start.

## December 2026

### 31 December: the website
- One menu for the whole app: Long videos, Shorts, History, SEO Studio, Settings.
- A topic box: type a topic or a short prompt and the video is about that. A true story is looked up on Wikipedia first and
  refused, with the reason, when the safety rules do not allow it.
- History is its own page: every finished video and set of clips, search, other versions folded under the best one.
- SEO Studio got the same menu and look.

### 29-30 December: judged like a viewer
- **View potential** (`potential.py`): the fixed "5/10" in the code became a measured estimate of story, title, thumbnail,
  opening and edit, each with its reason.
- Sound of the place for every scene, things before scenery, who a sentence is about and whose photo a picture is
  (`cast.py`), thumbnails with real faces.
- A hard limit of 4 US dollars of Claude calls per long video.
- "Look for real photos again": a second version from the same script and voice, for free (`again.py`).

### 28 December: a told story makes itself
- No stop for approval between the click and the finished file. The story is told twice and the better telling is kept;
  Claude Fable judges, Claude Opus writes (`judge.py`, `youtuber/story.py`).
- Old film of the story's own places, searched shot by shot (`oldfilm.py`, `storyfilm.py`).

### 25-26 December: real pictures first
- Real archive photos for every sentence where they exist, with maker, licence and credit (`archive.py`); small photos
  enlarged on the PC (`hdphotos.py`); a photo library of real rooms; at least 70% of the picture time must be real.
- The storyteller's voice: an open voice, every line heard back and recorded again when a word is wrong (`storyvoice.py`).
- A filmed host who really speaks parts of the video (`talkhost.py`).

### 21-23 December: the playbook
- How a video is written and edited became rules with numbers (`youtuber/`): the script playbook, a free check of how
  natural a script sounds, the cut plan, cards and maps, and the edit check for the finished file.
- Story mode: long true stories are written in five steps, in time order, through one person (`docs/STORY_PROMPT.md`).
- A free honesty and safety check for true crime and ghost stories (`fearcheck.py`), and the topic list with its rules
  (`topicbank.py`).

### 18-20 December: Autopilot and long videos
The first Autopilot run is dated 18 December, the first video with the presenter 20 December.

- **Claude as editor**: chooses moments, reviews them and writes titles, with a cost limit. Ollama stays as the free way.
- **Find a video**: what is trending in a niche and which video makes the best Shorts.
- **Autopilot**: from a niche to Shorts ready to post, with script, voice, captions, music and sound effects.
- **Long videos**: 10 to 20 minutes with chapters, title cards, subtitles, music, thumbnails and chapter times.
- **The presenter look**: a host filmed once from one photograph (`hostgen.py`) and a picture for every sentence.
- Market research: feeds, scores and a daily pick (`market/`), a music bank that never repeats a track (`musicbank.py`).

### 2-5 December: SEO Studio
- Keyword research, titles, tags, descriptions and an explainable score, with saved projects in SQLite (`seo/`).
- A temporary link to show the website to somebody else, read-only and without any spending (`start_share.ps1`).

## November 2026

### 26-27 November
- Pipeline upgrades: better captions, audio mixing and speed. A Windows desktop window for the website.

### 24-25 November: the start
- Stages 1 to 6: install and hardware test, download a YouTube video, transcribe with word times, pick highlights with a
  local model, render vertical captioned clips, one resumable command, and a local website with a job queue.
