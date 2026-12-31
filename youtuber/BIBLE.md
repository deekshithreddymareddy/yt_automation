# The YouTuber Bible (yt_shorts narration playbook)

Version 2026-12-21.1. This is the long, readable version of everything the writer is taught. The writer itself only
sees the compact `prompt_core.md` (about 2,300 tokens, cached) plus one genre card from `genres.json`. The free
local checker (`naturalness.py`, spec in `ARCHITECTURE.md` section 7) tests the same rules with numbers.

## 0. How to read this

**What "training" means here.** Claude's weights can't be fine-tuned by customers. The only Claude fine-tune Anthropic
ever offered was Claude 3 Haiku on Bedrock, and that model reaches end-of-life on 10 Sep 2026. A local QLoRA on the
RTX 5050 Laptop (8 GB) is possible on paper, but there is no legal training data for it yet, and a 7B model invents
facts. So "training the YouTuber" happens in five places:

1. **This playbook**, compressed into a cached prompt prefix.
2. **Original example lines** for each genre (an example library of before/after pairs, openings, chapter starts,
   endings and Shorts).
3. **The architecture of the writing steps**: a retention map in the plan, a loop ledger, re-hook devices and
   signposts handed out by code.
4. **A free local checker** that gates every script.
5. **A learning loop** that turns the channel's own results into a few short lessons in the prompt.

Research lens files: `scratchpad/youtuber/research/{craft,fear,genres,gap,data,finetune}.md`.

**Evidence tags.**
- **[O]** An official YouTube page or policy.
- **[R]** Peer-reviewed research.
- **[P]** Practitioner or creator guidance. These are heuristics.
- **[M]** Our own market study: YouTube Data API v3, 343 videos and 3,283 comments, December 2026. Data, not proof
  of cause.
- **[H]** A house rule: a starting threshold that the learning loop retunes from the channel's own numbers.

**Ground rules that never change.**
- Exact facts and no invented quotes.
- Scripts never repeat.
- Victims are treated with respect.
- No creator's script lines are ever copied.
- No YouTube transcripts are scraped. We learn techniques and write originals.

---

## 1. Why the first video sounded like a documentary

From the first real video (Dyatlov Pass, run 34a0f272, `captions1.srt`, 9:51):

| Measure | Dyatlov | Target | Verdict |
|---|---|---|---|
| Pace | 146 wpm overall, 175 wpm while speaking | 150-165 | ok, a touch slow |
| Sentence length | mean 10.7-10.8, sd 4.3-4.5, max 22-30 | mean 8-14, sd ≥ 3, max 25 | ok |
| Rhythm variety (CV) | 0.40 | ≥ 0.55 | too even |
| "you" per 100 words | **0.00** | 1.0-2.5 | missing |
| "I / we / let's" | **0** | ≥ 3 per script | missing |
| Contractions per 100 words | **about 0** | ≥ 2.0 | missing |
| Questions | 4 in 10 min, none after 5:50 | 1 every 150-300 words | low |
| Longest stretch with no turn | four stretches of about 60 s | ≤ 35-60 s | too long |
| Sentences that start with a date | 18 of 134 (13%) | ≤ 8% | logbook rhythm |
| Report wording ("the file records", "investigators would later say") | 16 | 0-3 | high |
| Mood lines with no fact ("Nothing on the slope moved") | 9 | 0-1 | filler |
| Pause before reveals | 0.0-0.65 s, never "..." | 0.7-1.2 s | flat reveals |
| Title promise paid off at | 1:01 | tease by 0:15 | late |
| Thumbnail promise paid off at | 1:21 | tease by 0:30 | late |

**Root cause: the prompts asked for exactly this.**
- `longform.py` FEAR_PLAN_SYSTEM and FEAR_CHAPTER_SYSTEM ask for a "documentary-style" channel and "a calm, grave
  narrator".
- fear_opening_role asks for "the past tense and the third person".
- FEAR_CHAPTER_SYSTEM limits "you" to placing the viewer at a location.
- The 28 example lines in FEAR_EXAMPLES contain 0 "you" and 1 contraction.
- `scriptwriter.py` SYSTEM_FEAR asks for "past tense, third person, a calm outside narrator" and "never a question to
  the viewer".

The facts, pace and sentence length were fine. **The fix is the voice, plus a few structural devices**, not a new
story engine. (Exact hooks are in ARCHITECTURE.md section 10.)

---

## 2. Persona: who is talking

| Rule | Source |
|---|---|
| A friend telling a story at night, not an anchor reading a file. The top horror storyteller on YouTube is described again and again as conversational, unscripted-sounding and non-performative: "like a friend who happens to be a good storyteller". | [P] sandboxx.us MrBallen profile; entreresource.com/mr-ballen |
| Calm, low and controlled. Fear comes from restraint. Enthusiasm shows only as anticipation right before a reveal ("and this is where it gets strange"). | [P] summify summary of a MrBallen interview |
| Speak TO the viewer. Use "you", "now", "here's the thing", "remember that detail". | [R] personalization principle meta-analysis (Ginns, Martin & Marsh 2013): conversational style beats formal style, d = 0.30 for retention and d = 0.54 for transfer, and the effect weakens when overdone |
| Humble and honest about uncertainty: say what's known, how we know it, and where the record goes quiet. | [P] Casefile's anonymous host approach; ATCP guidelines |
| No YouTube-ese filler: no "smash that like button", "without further ado" or "in today's video". | [P] vidIQ retention guide |
| Viewers in this niche say the narration they like is a **calm, steady, "normal talking voice"** that is "straight to the point, no intro, no padding". The narration they dislike is **theatrical, with drawn-out word endings**, and a narrator who **acts like an expert or judges the detectives**. | [M] 648 voice-related comments: 146 complaints vs 69 praise |

**Voice in numbers [H]:**
- "you/your" about 1 per 100 words in long form, up to 2.5 (hard floor 0.5, soft ceiling 4.0, because overdone personalisation
  backfires). Shorts: at least 1.5.
- "You" is the viewer today (what you'd ask, notice, weigh). Never put "you" in the room or the year ("you'd see his
  coat"). If it can be cut with nothing lost, cut it.
- At least 3 uses of I/we/let's in a long script. "I" only guides or judges. It never claims work that wasn't done ("I read
  the file twice", "I visited"): on a real case that is an invented fact, and the checker fails it (CLAIMED_ACTION).
- In fear stories the narrator is never amused: no "you'll like this", no guessing games about a death (FUN_TONE).
- Contractions: at least 2.0 per 100 words, and at least 60% of the pairs that could be contracted are.

---

## 3. The hook: the first 5, 15 and 30 seconds

| ID | Rule | Source |
|---|---|---|
| H1 | Line 1 (0-5 s, 15 words or fewer) holds the core tension or question. No greeting, no channel name, no "welcome back", no date as the first words. | [O] Creator Playbook "first 15 seconds" (blog.youtube): "Start off with something that will immediately grab attention", "let them see you, or your great content, first" |
| H2 | By about 15 s (about 40 words), say what the video is about and tease where it goes. | [O] same page: "Make it clear what your video is about early on", "Tease the rest of the video"; blog.youtube "four tips to hook your viewers" |
| H3 | Pay the title and thumbnail promise immediately: name the same object or fact in the first 15-30 s. A mismatch is the top cause of early drop-off. | [O] YouTube Help "Intro" key moment (support.google.com/youtube/answer/9314415): check that the title and thumbnail match the first 30 s |
| H4 | Rotate hook types so no two videos open alike (fear: cold_moment, anomaly, last_trace, artifact, ironic_reveal, open_question). A contrarian hook must be backed up in the body. | [O] four-tips page; [P] vidIQ hook types; [O] inauthentic-content policy (section 15) |
| H5 | Talk to the viewer at least once in the first 30 s, in this video's own words. | [R] personalization principle |
| H6 | Benchmark: 60% or more of viewers still watching at 0:30 for long form; 65% or more is strong. This is the hook's A/B metric. | [P] vidIQ, from its own channel data |
| H7 | The first minute loses the most viewers, so spend most of the effort there. Once the hook lands, stop *telling* viewers what they'll see and *show* it. | [P] MrBeast production memo (leaked, reported authentic) |
| H8 | The hook runs 30 s or less before the story proper. Drip-feed context; never front-load backstory. | [P] vidIQ; Epidemic Sound "how to hook your viewers" |
| H9 | **Fear cold open.** Open inside the strangest *true* moment, seen by an ordinary person. Give a date and place by sentence 2, never as the first words. Lead with the ONE detail that doesn't fit, not a summary. End on a concrete open question, then leave by the hook_exit that code hands out: time_jump, person, record, scene or stakes. (The first library left on "Let's go back..." in 39 of 40 openings.) Crime cold opens run 30-60 s. | [P] subscribr.ai, finaldraft/celtx on cold opens, ghostshorts.com |
| H10 | Never open on gore or a body as spectacle. The anomaly hooks better and keeps the ads. | [O] advertiser-friendly guidelines (answer/6162278) |

**What kills retention:**
- a slow or branded opener
- a date or place as the first words
- a backstory dump before the question
- a hook that isn't the title's promise
- hype the video can't pay off

(Dyatlov: date first, 7 flat sentences, and the title promise at 1:01.)

**Original example, same facts, YouTuber voice (from fear.md; illustration only):**
> "Their boots were still inside the tent. It's the northern Urals, February 26th, 1959, and a student on a search team
> has just found that tent, half buried on a bare slope. Nobody's in it. Investigators think it was around minus
> twenty-five that night, maybe minus thirty, in a storm. Why would nine experienced hikers walk out into that without
> their boots? The oldest page in the file is a route book, picked up five weeks earlier."
>
> (This one leaves by the `record` exit. The strangest true detail comes first, and the date sits in sentence 2.)

---

## 4. Open loops, re-hooks, plants and payoffs

| ID | Rule | Source |
|---|---|---|
| L1 | Curiosity needs a **specific, small gap** in something the viewer already partly knows. Ask concrete questions ("why were their boots still inside?"), never vague ones ("what happened is a mystery"). | [R] Loewenstein 1994, information-gap theory (CMU summary; PBS NOVA) |
| L2 | Keep at least one loop open at all times. Plant 2-3 major loops (the central question plus 1-2 secondary ones). Close every loop with a real answer or an honest "here's what the evidence says". | [P] creatoressentials "open loop"; Jay Acunzo: abused loops erode trust |
| L3 | Hook, pay off, then plant the next hook: when a loop closes, open the next one in the same paragraph. | [P] vidIQ hook-deliver cycle |
| L4 | Re-hook at every chapter start in 1-2 sentences: restate the live question in new words, use a callback, raise the stakes, or bring in new evidence. Re-engage about every 2-4 minutes (the memo marks minutes 3 and 6). | [P] MrBeast memo |
| L5 | Put strong material early. If the best moments sit late, move them up. | [O] YouTube Help key moments ("introduce compelling content earlier") |
| L6 | Don't telegraph: hint that something is coming, but never pre-announce the twist. | [P] MrBallen podcast summary |
| L7 | The Zeigarnik effect is real but **small** (meta-analysis d ≈ 0.15), so loops need real payoffs and can't carry a weak story. | [R] Zeigarnik 1927; meta-analysis summary |
| L8 | **Plant and pay off:** a detail mentioned casually in act 1 comes back as the reveal in act 2 or 3 ("Remember the boots?"). At least one pair per long video. | [P] fear.md R5.2; storytelling craft |
| L9 | Cheap re-hooks are banned: "coming up", "stay with me", "stick around", "later on" (already blocked by `longform.STALL`). Use a real device instead (section 4.1). | [H] gap audit |

### 4.1 Re-hook devices (code hands one to each chapter, rotating)

| Device | What it does | Original example |
|---|---|---|
| `question` | The live question again, in new words | "So how do nine people end up out there without their boots?" |
| `callback` | Brings a planted detail back | "Remember the coat on the hook? It matters now." |
| `stakes` | What it cost, or who's still waiting | "Two families were still writing letters to that address in March." |
| `evidence` | A new piece of the record | "And then the ferry log turns up, with one line crossed out." |
| `time_jump` | A spoken jump with a reason | "Three weeks later, the thaw starts, and the forest gives something back." |

### 4.2 Signposts (rotated, never repeated in a script)
No minimum. Use at most 1 per chapter and none when the chapter doesn't need one [H]. The first draft of this playbook asked
for "at least 1 per chapter", and the library came out over-seasoned:
- "now here's the thing"
- "but here's where it gets strange"
- "remember that detail"
- "hold on to that"
- "so what actually happened?"
- "and this is the part that bothers me"
- "here's what we know for sure"
- "keep that number in your head"
- "this is where the story turns"
- "now think about that for a second"

Code hands each parallel chapter its own pair, so two chapters written at the same time can't use the same phrase.

---

## 5. Story spine and pattern interrupts

| ID | Rule | Source |
|---|---|---|
| P1 | Link beats with **"but"** (a complication) or **"therefore / so"** (a consequence), never "and then". The link can sit mid-sentence. Up to five plain fact sentences in a row is fine when each adds something new. | Trey Parker & Matt Stone (NYU talk; No Film School) |
| P2 | A pattern interrupt is a **content change**: a new piece of evidence, a direct question, a time jump, a short one-line beat, or a tonal shift. Aim for one about every 30-60 s of narration (≈75-150 words). Visual changes are the editor's job. YouTube publishes no ideal interval, and over-editing backfires. | [P] autonolab; creatoressentials |
| P3 | "No dull moments." Pure logistics (dates, routes, gear) is told as what it changed, in voice, and ends on a hook (the library's `passage` items show how). | [P] MrBeast memo |
| P4 | Simple beats clever: one idea per sentence. | [P] MrBeast memo; broadcast style |
| P5 | Alternate pressure and release: build, release with a breath of context, then build higher. Never stack three reveals back to back. | [P] Storytelling Lab on MrBallen |
| P6 | The long-form middle is where retention breaks, so split it into 3-5 self-contained mini-arcs (setup → tension → payoff → next setup). | [P] George Blackman via Vidpros; autonolab |

**Turn budget [H]:** a turn (question, new evidence, but/except/nobody start, "remember", signpost, or a sentence of 5 words
or fewer; a bare "so" or "now" doesn't count) at least every 110 words on average. Never more than 160 words (≈60 s) without one. Dyatlov had four
stretches of about 60 s.

---

## 6. Spoken-writing rules (sound like a person, not a report)

| ID | Rule | Source |
|---|---|---|
| S1 | Address the viewer ("you"), spread through every chapter; narrator presence ("I", "we", "let's") at least 3 times. | [R] personalization principle |
| S2 | Contractions by default; keep the full form only for emphasis ("They did not come back."). | [O]/[P] UF/IFAS "Write the way you talk" (WC193) |
| S3 | One question every 150-300 words, never two in a row. Ask what the case asks. Never ask the viewer to guess a fact the next line gives. | [O] four-tips ("start with a question"); [H] |
| S4 | Signposts: at most 1 per chapter, no minimum, none repeated. "So" or "Now" starts at most one sentence in six, never two running. | [P]; [H] |
| S5 | Sentences: mean 8-14 words (aim for about 11), sd of 3 or more, max 25. Mix 2-5-word punches with 15-20-word lines. | [P] Human Kinetics broadcast writing (8-12 words); U. Arkansas (20 or fewer); Poynter |
| S6 | Write for the ear. Spell numbers, units and dates as spoken ("minus thirty degrees", "nineteen fifty-nine"). Attribution goes **before** the claim. | [O]/[P] UF WC193; IJNet broadcast writing |
| S7 | Read-aloud test: no parentheses, no semicolons, no stacked clauses, no tongue-twisters. | UF WC193 |
| S8 | Plain words: "used" not "utilized", "about" not "approximately", "later" not "subsequently". | [P] broadcast style |
| S9 | Name the person before any pronoun at the start of a scene ("Lyudmila Dubinina's foot...", not "Her foot..."). | [H] gap audit line 20 |
| S10 | Use the name or "he/she" instead of rotating epithets ("the young engineer", "the 23-year-old leader"). | Wikipedia: Signs of AI writing |
| S11 | Story present tense is allowed in scenes ("It's February 26th... a student has just found"). Record facts stay in the past ("police said"). | [H] gap audit after-lines |
| S12 | No mood lines without a fact ("Nothing on the slope moved", "The snow kept its silence"). They're filler, and they aren't in the record. | [H] gap audit (9 lines, 6% of Dyatlov) |
| S13 | Tag every claim's certainty out loud: record / reported / theory / unknown. | fear.md R4.1; async history guide |

---

## 7. Pacing and length

| Rule | Source |
|---|---|
| Plan long form at **155 wpm** (range 140-170). 10 min ≈ 1,550 words, 15 min ≈ 2,300, 20 min ≈ 3,100. Slow down at reveals and speed up in action. | ACX: about 9,300 words per finished hour ≈ 155 wpm; typecast.ai |
| Don't drag: in Guo, Kim & Rubin 2014 (6.9 M edX sessions), faster speakers kept engagement higher. Avoid going below 140 wpm. | [R] |
| Shorts: 160-180 wpm, near-zero setup. | [H] from W2 + H1 |
| Fear long form, market lengths: mystery and ghost winners run 13-15 min, horror stories about 29 min, true crime about 41 min (bodycam channels). Within the app's 10/15/20 choices: **15 for mystery/ghost, 20 for true crime**. | [M] data.md section 1 |
| YouTube chapters (description timestamps): market median every 80-95 s, first real chapter at 60-90 s, labels of about 2 words. Ours: 7 chapters per 10 min is on the market median, but the first came at 111 s. | [M] data.md section 3 |

Note: the app's existing constants are WORDS_PER_MINUTE 180 for explainers, FEAR_WPM 160, and FEAR_PRESENTER_WPM 148.
The checker uses the genre card's wpm only to judge a script's length against its target. It never changes voice speed.

---

## 8. Pauses and reveals

| Rule | Source |
|---|---|
| Before each key reveal: a short setup line, a held pause, then the reveal in a short sentence. Listeners remember words after a silent pause slightly better. | [R] MacGregor, Corley & Donaldson 2010, Neuropsychologia 48:3982 (modest effect) |
| **How the app pauses:** `voice.py` already turns "..." into real silence: 0.45 s, or 0.7 s when the piece after it is 6 words or fewer (REVEAL_WORDS). So the writer marks a held breath with "...", and the reveal after it is **6 words or fewer and ends its line**: the 6-word test counts everything up to the next "..." or line break, so one more sentence on the same line drops the pause to 0.45 s. No new token, no voice change. | voice.py `segments()` |
| Chill beat recipe: (1) a slow, ordinary setup sentence; (2) "..."; (3) the fact in plain verbs, in 10 words or fewer; (4) a beat; (5) one line of what it implies, or none. | fear.md R5.3 |
| Use at most one "..." per 120 words: too many pauses drag, and the reveals stop landing. | [H] |
| Use the senses instead of adjectives: what was heard, seen and smelled, and the temperature. Adjective-free facts are scarier and pass the "no invented details" test. | fear.md R5.6; M.R. James 1929 |

Original chill beat: "The search team counted the footprints... There were nine sets. Going down. Not one coming back up."

---

## 9. Endings

| ID | Rule | Source |
|---|---|---|
| R1 | The ending **answers** the opening question, or honestly ranks the answers. Viewers judge the whole video by its peak and its end. | [R] Kahneman, peak-end rule; [P] memo: "strong payoffs at the end" |
| R2 | Callback: the ending reuses a concrete detail from the hook. Checker: at least 1 content noun from the first 40 words appears in the last 80. | [H]; The Staircase finale returns to its opening image |
| R3 | Never signal the end early ("in conclusion", "to wrap up", "before we finish"). Once the payoff lands, close fast. | [P] memo: "endings must always be abrupt" |
| R4 | End screens use the last 5-20 s: keep the last line short and leave room. | [O] support.google.com/youtube/answer/6388789 |
| R5 | **Unsolved:** one honest status line, then ONE true physical detail (ideally the hook's), then stop. At most one question to the viewer. A bare "remains unsolved" card splits audiences. | fear.md R7; The Watcher reception |
| R6 | **Solved:** the evidence that settled it, the outcome in exact legal words, and one quiet line remembering the victim by name with a real detail. No music sting under the victim's name. | fear.md R7.5; NCVC |
| R7 | **Legend:** the most recent report, told as reported, then the last dated fact about the place. No verdict on ghosts. | longform FEAR_ENDINGS; M.R. James |

Original unsolved ending: "Nobody was ever charged. Nine trails left that tent. The file never says... why."

**Shapes.** Code hands out an `ending_shape`: last_record, hook_object, open_question or person. A present-day detail ("you
can still see it") is allowed only when a source states it. The first library used that move in 15 of 26 fear endings, and
on a real case it invites an invented detail.

---

## 10. Calls to action

| Rule | Source |
|---|---|
| No subscribe ask in the first 30 s, and never inside the hook. | [P] SocialBee; yttalk small experiment |
| At most one short, value-framed ask (15 words or fewer) right after the first big payoff (35-50% of the way through, as a loop closes and before the next opens), plus the end-screen pointer. Never between a setup and its reveal. At most 2 asks per long video. Shorts: none. No controlled study exists, so the learning loop A/B tests it (`cta.mid_ask`). True crime has it off: the first big payoff there is often the death. | [P] SocialBee; gofaceless |
| Comment invitations belong in the pinned comment and the description's closing question. The voice may ask one closing question in unsolved and legend videos. | existing plan prompt + fear.md R7.3 |

---

## 11. Per-genre playbooks

Every genre shares sections 2-10. A genre changes only the persona, hook, structure, pacing and ending. The compact
cards are in `genres.json`.

### 11.1 True crime, solved (fear)
- **Persona:** a calm friend who has read the whole case file. Centred on the victim, never a fan of the killer, and
  never judging the detectives ([M]: 11 complaints about narrators "acting like experts").
- **Hook:** the ordinary moment where something was wrong: a call, a car still running, a receipt. The question is
  *how* they were caught, or *why* it took so long.
- **Structure:**
  - cold open (30-45 s)
  - the victim as a person: name, age, one real detail
  - the timeline to the event
  - the investigation (each lead opens a small loop)
  - the break, about 2/3 in
  - the court outcome
  - the ending, about the victim
- **Market:** true crime runs long (median 41 min in the top results). Template titles that work: dramatic irony ("X
  Has No Idea...", median 130k views/day) and authority discovers ("Cops Find...", 86k) [M].
- **Never:** "monster", "mastermind", "evil genius", "kill count"; a nickname for the killer; a manifesto.

### 11.2 Unsolved case or disappearance (fear, the default)
- **Persona:** an investigator-friend at night, honest about where the record goes quiet.
- **Hook:** the one anomaly; close on a concrete question, then the hook_exit you're given.
- **Structure:**
  - who they were and how we know
  - the timeline to the last trace
  - the search, with one reveal per chapter
  - the strangest evidence, about 2/3 in
  - 2-3 serious theories, each with its best evidence and biggest problem
  - the detail no theory explains, as a callback
- **Market:** "unsolved/mystery" words in titles do **0.48x** the median views/day [M]. Prefer a concrete-object or
  dramatic-irony title.
- **Never:** "remains a mystery", "we may never know", "the truth is out there"; inventing an answer; naming a
  living person who was never charged as a suspect.

### 11.3 Ghost story, haunting, legend (fear)
- **Persona:** a storyteller by the fire who keeps one foot in the record.
- **Hook:** a witness's ordinary moment in a familiar place, attributed ("a night porter said...").
- **Structure:**
  - the documented history (dates, deaths, buildings)
  - how the legend grew
  - the strongest reports, each attributed
  - the fair rational explanations
  - the latest report, then the place today
- **Craft:** M.R. James (1929): reticence over blatancy; familiar settings and ordinary objects (a whistle, a door, a
  phone); the unexplained stays unexplained. Shorts rely on uncertainty, not jump scares.
- **Never:** the supernatural stated as fact; "proof", "caught on camera" or "real ghost" unless the video has it.

### 11.4 Creepy or dark history (fear)
- **Hook:** a checkable, unsettling fact or object, not a date.
- **Structure:** a cause-and-effect chain of decisions, with the human cost centred on named people and handled with
  care.
- **Ending:** the hook's object, now understood.

### 11.5 History
- **Persona:** the friend who just read something wild. Dry asides are fine; facts are strict, because history
  viewers fact-check.
- **Hook:** a checkable surprise, not a date.
- **Structure:** one central question held open, a cause/effect chain, then the answer.
- **Never:** date dumps; myths (vomitorium); AI images presented as archival.
- Source: async.com history guide; Creator Handbook on OverSimplified.

### 11.6 Facts / Top N
- **Shape:** never reveal the whole list; second-strongest first, strongest last.
- **Items:** each one is setup → twist → bridge, and items vary in length.
- **Ending:** #1 plus a callback.
- Source: Social Media Examiner on retention.

### 11.7 Science
- **Method:** open with the common wrong answer and let the viewer commit. Break it, then build the right model with
  one analogy.
- **Why:** Derek Muller's PhD: videos that state the misconception and then dismantle it teach more than clear
  expository ones (Scientific American; THE Journal).
- **Ending:** the corrected idea plus what it means for you.

### 11.8 Space
- **Tone:** calm awe.
- **Numbers:** every big number becomes a reused everyday object, and the math is computed, never guessed. Zoom out
  in steps.
- **Ending:** perspective back on the viewer.
- Sources: Cartoon Brew on Epic Spaceman; vexub.

### 11.9 Biography
- **Shape:** open on the defining moment, then go back. Keep only origin details that pay off, and name the turning
  point.
- **Never:** "he must have felt"; invented dialogue.
- **Ending:** the opening moment again, now understood.

### 11.10 Finance / business stories
- **Shape:** stakes or the number first, then "how?". Then the rise, the warning signs, the pivot, the fall and the
  lesson.
- **Language:** "alleged" until convicted; no advice.
- **Ending:** the lesson plus where they are now.

### 11.11 Tech
- **Shape:** start with a problem the viewer has, then the naive explanation, then how it really works (one
  analogy).
- **Language:** define each term once; no ad tone.

### 11.12 Places (abandoned, lost, unexplained)
- **Persona:** an investigator on site.
- **Shape:** a specific strange question; documented facts first; theories ranked by evidence.
- **Ending:** the likeliest answer plus the one detail that still doesn't fit.

---

## 12. Shorts

| Rule | Source |
|---|---|
| State the anomaly in the first 2 s, spoken; no greeting, no setup. | [P] vidIQ hooks; Social Media Examiner |
| Length sets the scene count, one narrated line per scene: 30 s = 5-7, 45 s = 8-10, 60 s = 11-14. | [P] ghostshorts.com |
| Shape: use the `short_shape` code hands out (straight, question_first, object_last, countdown). The classic one is anomaly → 1-2 lines of context → 2-4 escalating facts → the reveal or honest unknown **last** → a last line that echoes line 1, so the replay loops. | [P] SME curiosity loops; vidIQ looping |
| Never "watch the full video" (a fast path to low retention), "follow for more" or "subscribe". "Part 2" only if part 2 exists. | [P] SME |
| Same voice: "you" once or twice, contractions, one "..." before the turn. | [H] |
| Market: fear Shorts have a median length of 66 s. Under 30 s gets the most views/day (34.8k); 2-3 min does well too (23.3k). Hashtags appear in 75% of them (4.4x median views/day). Story-hook titles beat case-file titles in Shorts. | [M] |

---

## 13. Titles, thumbnails and chapters

| Rule | Source |
|---|---|
| Long fear titles: 40-60 characters (median 49), **Title Case (94% of the market)**, with the case, person or place name (~90%), no question mark (3% overall, 0% in the top quartile), and at most one ALL-CAPS word. | [M] data.md section 2 |
| Templates by median views/day: dramatic irony 130k, authority discovers 86k, a specific place or object 67k, caught on camera/911 48k (only when true). "Unsolved/mystery" wording gets 1.9k. | [M] |
| Questions at the end of titles averaged 0.82x views; "bounded" titles about 1.5x. | [P] vidIQ 4M-title study 2026 (observational) |
| Thumbnails: simple and high-contrast; 0-3 words is the most common breakout pattern; 69-80% show a face. In horror, clean beats busy AI. | [P] vidIQ thumbnail study 2026; Virvid (small vendor test) |
| Never a body, an injury or a minor in distress on a thumbnail. No profanity or gore words in the title or thumbnail (limited or no ads). | [O] answer/6162278 |
| Our first title had no searchable case name ("Dyatlov Pass") and was in sentence case. | [M] section 7 |

**Conflict to resolve:** the current plan prompt asks for sentence case, but the market is 94% Title Case. This is
listed as a hook (ARCHITECTURE.md section 10) and should be tested by the learning loop.

---

## 14. Banned AI and report phrases

The checker flags all of these outside real quotes, and prompt_core lists them.

- **A1, banned words.** Words that show up far more often in AI text (Kobak et al. 2024, 14 M PubMed abstracts:
  "delves" ×28, "showcasing" ×10.2, "underscores" ×10.9; Juzek & Ward 2024, 21 focal words; Wikipedia: Signs of AI
  writing): delve, tapestry, testament, pivotal, intricate, underscore, showcase, boasts, realm, garnered,
  groundbreaking, meticulous, crucial, comprehensive, multifaceted, vibrant, enduring, interplay, foster, robust,
  leverage, notably, nuanced, "rich history", "Additionally," as an opener.
- **A2, constructions.** "stands/serves as a testament/reminder", "a pivotal moment", "left an indelible mark",
  "deeply rooted", "setting the stage for", "it's not just X, it's Y" (at most 1), trailing "-ing" commentary
  (", highlighting..."), "In conclusion/Overall/In summary", "some experts argue" with nobody named, and three
  adjectives in a row.
- **A3, report voice.** "It is important to note", "it should be noted", "according to reports" as an opener,
  passive chains ("was found to have been"), "the individual(s)", "the aforementioned", "approximately",
  "subsequently", "commenced".
- **A3b, Dyatlov-specific report voice.** "the file records/set down", "the record holds/shows", "investigators
  believed/read/would later say", "medical examiners found", "detected", "account for", "It stood on", "belonged to".
- **A4, hype.** "you won't BELIEVE", "the most terrifying ... ever", INSANE, mind-blowing, and unbacked superlatives.
  Fear also bans terrifying, horrifying, chilling, disturbing, scariest, shocking (`fearcheck.HYPE`, already a hard
  rule). eerie, sinister and gruesome are capped at 1 per video.
- **A5, stock fear phrases.** "shrouded in mystery", "little did they know", "remains a mystery", "to this day, no
  one knows", "the debate remains open", "only time will tell", "the rest is history", "what happened next will
  shock you".
- **A6, uniform rhythm.** A sentence-length sd under 3, or 4 or more sentences in a row within ±2 words of each other
  (Wikipedia's "short, evenly sized sentences").
- **A7, invented quotes.** Quotation marks only around text that is in the sources. A reconstruction must be
  signposted.
- **A8, mood filler.** A sentence with no number, name or concrete record fact that matches the mood lexicon
  (silent/silence, "nothing moved", "wind scours", "snow settles", "stayed empty").

---

## 15. Ethics and monetisation (hard gates)

| ID | Gate | Source |
|---|---|---|
| E1 | No invented quotes, dialogue, thoughts or feelings. | owner rule; ATCP; CSU true-crime ethics |
| E2 | No guilt language next to a living, unconvicted person. Use "was questioned", "was never charged". Never name a suspect the source doesn't name. | ATCP UK; SPJ Code of Ethics |
| E3 | No gore beyond the cause of death in one sentence; no moment-of-death narration; no sexual-violence detail. | [O] answer/6162278 (limited/no ads); answer/2802008 |
| E4 | Victim first, as a person; never mock; never invent what a relative felt. | NCVC; Ofcom; Channel 4 factual guidelines |
| E5 | Recent tragedies and active missing-person cases are out (the channel rule: at least 40 years old, no active cases). | [O]; channel rules |
| E6 | Legends and paranormal claims labelled as claims. | fear.md R4.6 |
| E7 | Credits and sources in the description. | channel rule |
| E8 | **The viewer is addressed as a viewer, never cast as the victim** ("imagine you're her" stays banned, see `fearcheck.YOU_AS_VICTIM`). | owner rule; fearcheck |
| Y1 | Every script must be structurally different, not a re-skin. YouTube's inauthentic-content policy (July 2025, clarified July 2026) names "narrative stories with only superficial differences between them". Rotate hook type, re-hook devices, signposts, chapter shapes and endings. | [O]-reported: TechCrunch 2025-07-09 and 2026-07-20; answer/1311392 |
| Y2 | Never "designed to be distressing or emotionally manipulative to chase views". | TechCrunch 2026-07-20 |
| Y3 | Reading other people's text aloud is not monetisable reused content. Write originals and never paraphrase a source sentence by sentence. | [O] YPP policy |

---

## 16. What viewers say about narration (our comment study, [M])

- **#1 complaint: an AI or synthetic voice** (124 comments in 18 of 25 videos). 22 ask for a real human voice. → This
  is a voice-engine matter (Chatterbox test running), but the script helps: natural turns, contractions and pauses
  make TTS sound less robotic.
- **Pronunciation** (40 comments, read as proof of a "lazy AI channel") → every proper name gets a `say_as` entry
  (voice.py `plan_say_as`).
- **Fact consistency** (22 comments: two different years for one event) → one value per fact across the script,
  title, on-screen text and description (checker: numbers consistency).
- **Theatrical delivery and drawn-out endings** (16 comments) → calm persona, no stretched words.
- **Editorialising** (11 comments) → no judging the detectives, and theories stated fairly.
- **Praise:** calm and steady (9); "straight to the point, no intro, no padding" (12, with 3.1k likes); an on-screen
  timeline (9); real evidence; respect for victims; plain words over self-censoring.

---

## 17. Before and after (from the gap audit; same facts, nothing added)

| Before (documentary) | After (YouTuber) |
|---|---|
| "On 26 February 1959, a student searcher found a tent half buried on a bare slope." | "A tent, half buried on a bare mountain slope. A student on a search team has just found it, on February 26th, 1959." |
| "The inquest file and the searchers' accounts record what was found, but not why." | "Now, we know exactly what the searchers found. It's all in the inquest file and in their own accounts. What none of it tells us is why." |
| "Investigators would later say the tent had been cut open from the inside." | "And then there's the tent itself. Investigators later said it had been cut open... from the inside." |
| "Then the searchers looked again. Minus thirty, in a storm. Their boots were still inside the tent." | "Now think about that. Minus thirty. A storm. And their boots?... Still inside the tent." |
| "He was the only one of the ten who came home." | "Remember that name, because Yuri Yudin is the only one of the ten who ever came home." |
| "One explanation is a slab avalanche." | "So what really drove them out of that tent? The leading answer is a slab avalanche." |
| "What the record shows is simpler. Nine trails left the tent..." | "So forget the theories for a second. Here's what we actually know. Nine trails left that tent..." |

Measured on 25 such pairs:

| Measure | Before | After |
|---|---|---|
| you/we per 100 words | 0.00 | 0.99 |
| contractions per 100 words | 0.00 | 2.64 |
| questions | 1 | 7 |
| CV | 0.39 | 0.71 |
| passive | 6 | 2 |
| date-led sentences | 4 | 1 |

Fact notes from the audit:
- The chapter 2 title "Ten students" is wrong: Zolotaryov was not a student.
- The source says "eight or nine sets of footprints".

---

## 18. Sources (by lens file)

- **craft.md:**
  - blog.youtube Creator Playbook, first 15 s, and "four tips to hook your viewers"
  - support.google.com/youtube/answer/9314415 (key moments) and answer/6388789 (end screens)
  - vidIQ retention, intros and hook guides
  - MrBeast production memo (alexanderjarvis.com)
  - Loewenstein 1994 (CMU and PBS summaries)
  - Zeigarnik 1927 and its meta-analysis
  - Parker & Stone (The Hustle, No Film School)
  - autonolab and creatoressentials on pattern interrupts
  - MacGregor, Corley & Donaldson 2010
  - Kahneman peak-end rule (lawsofux)
  - Ginns, Martin & Marsh 2013 (Cambridge Multimedia Learning)
  - UF/IFAS WC193; Human Kinetics; U. Arkansas; IJNet
  - ACX; typecast.ai; Guo, Kim & Rubin 2014
  - SocialBee; gofaceless
  - Kobak et al. 2024 (arXiv 2406.07016); Juzek & Ward 2024 (arXiv 2412.11385)
  - Wikipedia: Signs of AI writing
  - TechCrunch 2025-07-09 and 2026-07-20; socialmediatoday
- **fear.md:** S1-S24 (sandboxx; Wikipedia MrBallen; entreresource; summify; subscribr; Final Draft and Celtx;
  ghostshorts; NCVC; Storytelling Lab; Casefile; YouTube violent/graphic, EDSA, advertiser-friendly and YPP
  policies; Ofcom; Channel 4; vidIQ Shorts hooks; Social Media Examiner; ATCP; SPJ; M.R. James 1929; The Watcher and
  The Staircase reviews; vidIQ title and thumbnail studies; Virvid; DocumentaryTube).
- **genres.md:** Videomaker narration; Perell; No Film School; Vidpros/Blackman; Descript curiosity gap; autonolab
  3-act; async history; Kurzgesagt process; Social Media Examiner; Opus; vidIQ looping; Creator Handbook; Plugged
  In; Scientific American and THE Journal on Muller; Cartoon Brew; vexub; faceless-directory; OutlierKit; fluxnote;
  gotranscript; Boords; Overseer; LBB; TechSmith; Vidico; The Explainers; siit; The Line-Up.
- **data.md:** YouTube Data API v3 study (1,096 quota units, 343 videos, 3,283 comments; aggregates in
  `youtuber/data/market_study.json`).
- **finetune.md:** Anthropic models overview and pricing pages; Bedrock model cards; the Claude 3 Haiku fine-tune GA
  announcement; bitsandbytes and Unsloth docs; Ollama import docs; Qwen licences; Anthropic Commercial Terms D.4.
- **gap.md:** our own measurements (`scratchpad/youtuber/tools/gap_metrics.py`, `research/gap_metrics.json`).
