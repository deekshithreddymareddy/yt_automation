# Wiring the YouTuber playbook into the app

**Status: applied (22 December 2026).** The change is in the app. The patch file it came from (`youtuber/wiring.patch`) was removed on 1 January 2027: it no longer fitted the files. What is on, and
how to switch parts off, is in `youtuber/STATUS.md`. The files have changed since: where this note and the code differ, the
code is right. Section 6 is kept as a record of what the patch changed. No paid Claude call has been made with it: how the scripts really
sound is known only after the first real video.

**Explainers do not get the playbook.** They are made exactly as before (`tests/test_explainer_unchanged.py`); what is said
about explainers below was the first plan.

If a hunk fails, place it by hand: every hunk names its function, and section 2 says what it is for.
`test_every_override_still_finds_its_sentence` fails when the other job has reworded a sentence that `writer.OVERRIDES`
replaces. Update that pair, or drop it if the contradiction is gone.

## 1. What changes for a video

1. **Plan.** The prompt gains the plan block and asks for `retention_map`. The result is frozen in `plan['youtuber']`.
2. **Openings and chapters.** The system prompt ends with one block: core, genre card, 4 examples, lessons. It is the same
   for every call, so it is cached. After `</video_plan>` each chapter gets its loop ledger, re-hook, plants, signposts and
   subscribe rule.
3. **After the chapters.** Free autofix before the judge reads.
4. **After the review, before the fact check.** The voice gate, then the check against older videos. No line changes after
   the fact check, except its own corrections. One small paid call rewrites at most 16 stiff lines, only if a
   chapter needs it and the budget guard has room.
5. **At the end.** A free pass, notes for the creator, and `run['youtuber']` for the learning loop.

Shorts get the same core with the Shorts rules, 2 examples and one `short_shape` per script.

## 2. Hunk by hunk

| File | Change | Why |
|---|---|---|
| `claude_ai.py` | `voice_fix` route; `PLAYBOOK_TOKENS` and `PLAYBOOK_PREFIX` added to the measured step sizes | without them the budget guard would book each video about $0.03 too low |
| `judge.py` | voice anchors: a score of 1 also for a template (So/Now openers, one reveal setup), 3 also for over-seasoned; `voice_fix` in `CUT_ORDER` before the review | the judge penalises tics; the fix never takes a judge gate's room |
| `longform.py` | `chapter_system(genre, plan)`; `write_plan(youtuber=...)`; tails; opening and ending roles follow hook_exit and ending_shape; the old fear examples are dropped when a kit is present | removes rules that contradict the block |
| `scriptwriter.py` | `write_shorts(youtuber=...)` | Shorts |
| `autopilot.py` | builds the kits, runs the gate, stores the usage file and `run['youtuber']` | the flow |
| `tests/` | expected values that change on purpose, and `test_youtuber_wiring.py` | |

Without a kit (`youtuber=None`) the writer prompts are byte-identical to today's.

A whole chapter goes back to Claude only for an invented quote or a copied example (`naturalness.RETRY`). Everything else
waits for the line fix, because `write_chapter` sends a chapter back at 3 soft notes and that costs about $0.11.

### Decide together with the other job

`longform.py` now also holds `STOCK_LINKS`, `link_line` and `stiff_problems`, not yet called when this was written.

- **Stock links.** With a kit, do not add `link_line(plan, index)` to a chapter: `writer.tail` already hands out signposts, and
  the core bans stock phrases. Keep `drop_stock_links`; it does no harm.
- **`stiff_problems`.** It is a free check like the gate here. If it triggers a paid chapter retry, keep only one of the two
  as the paid trigger, or a stiff chapter is paid for twice.

## 3. Test results on the scratch copy

18 of the app's test modules, offline, no GPU: 706 tests before the patch and 712 after, with the **same 14 failing in both**.
They come from the current, half-edited state of the files. The day before that edit it was the same 7 in both.

Two of the 14 pin explainer prompts byte for byte (`test_explainer_unchanged` and the explainer digest in
`test_autopilot_fear`). Explainer videos get the playbook too, so they will still differ once the other job is done: check
the new prompts and re-record them on purpose.

## 4. Cost under the $2 cap

**Now** (simulation of 22 December, fear, no Claude call; the tables below are from before the wiring):

| Length | Ordinary run | With every repair | Answers longer than expected |
|---|---|---|---|
| 10 min | $1.955 | $1.924 | $1.91 to $1.93 |
| 15 min | $1.858 | $1.952 | +10%: $1.981. +20%: $1.995, fact check at low effort. +30%: no fact check |
| 20 min | $1.967, fact check at low effort | | +10%: no fact check |

No simulated run passed $2.00. In theory one can, by about $0.06: a request near the limit keeps a least number of tokens,
and an answer that uses all of them costs more than was expected. A run without a fact check is stopped or noted, so make 10 or 15 minutes.

Tokens are counted as characters / 3.6. Prices are those in `claude_ai.py`.

| 10-minute video | Fear | Explainer |
|---|---|---|
| 2 openings on Fable (1 cache write, 1 read) | $0.018 | $0.018 |
| 5 chapters and the wrap-up on Opus (1 write, 5 reads, tails) | $0.014 | $0.011 |
| plan (2,300 / 2,000 tokens in, about 400 out) | $0.018 | $0.017 |
| **always on** | **$0.050** | **$0.045** |
| voice_fix, when needed | +$0.024 | +$0.024 |
| no cache hit at all, plus voice_fix | about $0.15 | about $0.12 |

A Shorts request costs $0.008 more (fear) or $0.006 (explainer).

The app's own whole-video budget simulation (`tests/test_judge.py`), before and after:

| Length | Before | After | voice_fix fits as well |
|---|---|---|---|
| 10 min | $1.920 | $1.954 | yes |
| 15 min | $1.801 | $1.833 | yes |
| 20 min | $1.989 | $1.999 | no |

The same optional steps run and are cut as before. In the simulation the guard puts the openings on Opus, which is why the
increase is smaller than in the first table.

**20-minute videos have no slack left.** With the full block the simulated fact check was refused at the cap. They therefore
get a short block (about 1,000 tokens net, no plan block, no examples: `writer.LIGHT_MINUTES`) and end $0.001 under the cap.
One longer answer than expected can still cost such a video its fact check, as it can today. Make 10 or 15 minute videos, or
save elsewhere first.

## 5. Optional, for the owners of those files

- `voice.py segments()`: the 0.7 s reveal pause needs 6 words or fewer up to the next line break. Measure to the end of the
  sentence instead.
- `longform.py STALL`: "coming up" also matches "coming up too fast". `naturalness.py` has the corrected pattern.

## 6. The patch

```diff
--- a/claude_ai.py
+++ b/claude_ai.py
@@ -85,6 +85,8 @@
     # effort change can invalidate the cached judge prefix (rubrics + case file) that all of a video's judge calls share.
     'pitch': (None, 'medium'),
     'judge': (FABLE_MODEL, 'medium'),
+    # At most 16 stiff lines the free voice gate flagged, rewritten one by one (youtuber/gate.py).
+    'voice_fix': (None, 'low'),
 }
 EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
 # Over the soft cap a routed step drops to this model, the cheapest of the three.
@@ -118,6 +120,7 @@
 # Steps not seen in that run (idea, critic, package, factcheck, short) are sized from their prompts: the package
 # and the fact check read the finished script (~1.4k words) and the fact check the case file too.
 STEP_TOKENS = {
+    'voice_fix': (1700, 1400),
     'idea': (6000, 4000), 'plan': (9000, 17700), 'opening': (7500, 5100), 'chapter': (7000, 4250),
     'wrapup': (6000, 1900), 'critic': (8000, 2000), 'package': (6000, 3000), 'factcheck': (9000, 4000),
     'short': (3000, 4000),
@@ -143,6 +146,13 @@
 # Tokens of that shared prefix in one call (run 34a0f272: system prompt ~1k + plan outline ~4k of ~7k), for the
 # budget guard's expected price of the chapter batch (judge.Guard); the router keeps pricing calls uncached.
 PREFIX_CACHE_TOKENS = {'opening': 5000, 'chapter': 5000, 'wrapup': 5000}
+# What the YouTuber playbook adds to those measured sizes (youtuber/writer.py): (input, output) tokens a call, and its
+# share of the cached prefix. Videos of 20 minutes get a shorter block (writer.LIGHT_MINUTES) and spend less than this.
+PLAYBOOK_TOKENS = {'plan': (2400, 300), 'opening': (1870, 0), 'chapter': (2150, 0), 'wrapup': (2130, 0)}
+PLAYBOOK_PREFIX = 2080
+STEP_TOKENS.update({step: (STEP_TOKENS[step][0] + more, STEP_TOKENS[step][1] + out)
+                    for step, (more, out) in PLAYBOOK_TOKENS.items()})
+PREFIX_CACHE_TOKENS.update({step: size + PLAYBOOK_PREFIX for step, size in PREFIX_CACHE_TOKENS.items()})
 DEFAULT_STEP_TOKENS = (4000, 3200)
 # Callers size max_tokens for their own effort on Opus. A step routed to Fable, or to a higher effort, thinks
 # longer, and a turn cut off at max_tokens is paid for and then thrown away, so it gets at least this much.
--- a/judge.py
+++ b/judge.py
@@ -142,11 +142,13 @@
 HYPE_1 = 'hype words, a question, or an invented detail does the work'
 # Natural spoken delivery (owner, 2026-12-21: "how a youtuber explains to his viewers"); the first real script read
 # like a documentary voice-over ("The inquest file and the searchers' accounts record what was found, but not why.").
-STIFF_1 = 'reads like a report or a documentary voice-over: no "you", no contractions, long formal sentences'
-SPOKEN_3 = 'mostly spoken, with stretches of stiff report phrasing or one sentence length throughout'
+STIFF_1 = ('reads like a report or a documentary voice-over: no "you", no contractions, long formal sentences; '
+           'or it is one template: sentence after sentence starts with So or Now, the same setup before every reveal')
+SPOKEN_3 = ('mostly spoken, with stretches of stiff report phrasing or one sentence length throughout; '
+            'or over-seasoned: a "you", a question or a "..." in nearly every sentence')
 SPOKEN_5 = ('a real YouTuber talking to the viewer: "you", contractions, short spoken sentences mixed with longer ones, '
-            'a real question now and then, natural turns ("And this is where it gets strange."), a pause before each '
-            'reveal, facts still exact')
+            'a real question now and then, turns that come from the facts, a pause before each reveal, facts still exact, '
+            'and nothing the narrator claims to have done himself')
 
 RUBRIC_LIST = (
     # --- fear -------------------------------------------------------------------------------------------------------
@@ -798,7 +800,7 @@
 # judge gates are the most protected optional steps (owner rule 5: Fable picks the scripts), and the package and the
 # fact check are mandatory: their room is reserved from the start, so no optional step can ever spend it.
 CUT_ORDER = ('swap', 'second_rewrite', 'rewrite', 'opening_retry', 'fable_openings', 'pitch_retry', 'plan_high',
-             'review_full', 'review', 'opening_judge')
+             'voice_fix', 'review_full', 'review', 'opening_judge')
 # Never cut by the guard: gate 1, the pitch judge (it picks the story).
 NEVER_CUT = ('pitch_judge',)
 # Steps still ahead that are reserved when a less protected step is decided (contingent retries are not reserved).
@@ -957,6 +959,8 @@
     def cost(self, item: str) -> float:
         judge = self.judge_cost()
         rewrite = self.price('chapter') + judge
+        if item == 'voice_fix':
+            return self.price('voice_fix')
         if item == 'swap':
             return judge
         if item in ('rewrite', 'second_rewrite'):
--- a/longform.py
+++ b/longform.py
@@ -32,6 +32,7 @@
 import history
 from scriptwriter import MAX_HOT, MOODS, clean, cut
 from seo.nlp import relevance, similarity, tag_cost, tokens
+from youtuber import writer as playbook
 
 log = logging.getLogger(__name__)
 
@@ -713,8 +714,11 @@
     return FEAR_PLAN_SYSTEM if genre == 'fear' else PLAN_SYSTEM
 
 
-def chapter_system(genre: str = 'explainer') -> str:
-    return FEAR_CHAPTER_SYSTEM if genre == 'fear' else CHAPTER_SYSTEM
+def chapter_system(genre: str = 'explainer', plan: dict | None = None) -> str:
+    """The chapter prompt; with a plan that carries the YouTuber playbook (plan['youtuber']), that block at its end:
+    the same bytes for every chapter of the video, so it sits in the cached prefix."""
+    system = FEAR_CHAPTER_SYSTEM if genre == 'fear' else CHAPTER_SYSTEM
+    return playbook.wire(system, ((plan or {}).get('youtuber') or {}).get('block', ''), SPOKEN_STYLE)
 
 
 def picture_rules(plan: dict) -> str:
@@ -1234,6 +1238,7 @@
     """Chapter 1 of a fear story: the cold open in five beats, told as a story (PLAN 2.3, its exact wording)."""
     budget, at = beat_words(words, 'fear'), beat_clocks('fear')
     raised = [loop['question'] for loop in plan.get('open_loops') or [] if loop['opened_in'] == 1]
+    kit = bool(plan.get('youtuber'))  # the playbook hands out how the hook is left, and brings its own examples
     lines = [f'''Chapter 1 is the whole cold open, 5 segments in this order. It is told as a story, in the past tense, by a host
 talking straight to the viewer like a YouTuber: calm and low, contractions, short spoken sentences, and a real
 pause ("...") before the wrong detail. The people in the story are "he", "she" and "they"; "you" is only the
@@ -1241,11 +1246,11 @@
 Segment 1 [{at[0]}], about {budget[0]} words. Start inside the moment in opening.cold_open, as the ordinary person
   there saw or heard it, with the exact time and place. The first sentence is hook_line, word for word. Give
   the one most unsettling detail the record supports. Say THAT something was wrong, never how or why. End on
-  an unresolved image, not a question. caption: the date and place, e.g. "26 DECEMBER 1900 · FLANNAN ISLES".
-Segment 2 [{at[1]}], about {budget[1]} words. Step back. Who they were, with one real human detail (a job, a habit,
+  an unresolved image{" or one concrete question" if kit else ", not a question"}. caption: the date and place, e.g. "26 DECEMBER 1900 · FLANNAN ISLES".
+Segment 2 [{at[1]}], about {budget[1]} words. {"Enter it by the hook_exit given below" if kit else "Step back"}. Who they were, with one real human detail (a job, a habit,
   a plan for the next day); where; when; and how we know ("the keeper's log", "the inquest", "local papers";
   for a legend "the story goes", "locals say"). Then the threat: what is still unexplained. State the central
-  question once, plainly.
+  question once, plainly{" (not again if segment 1 asked it)" if kit else ""}.
 Segment 3 [{at[2]}], about {budget[2]} words. Answer the cold open's immediate question in full: what was found,
   heard or said, told as actions in order. Hold nothing back of THIS answer. Do not explain the central
   mystery or anything in held_back.
@@ -1253,14 +1258,15 @@
   State the one fact in opening.wrong_detail flat and once, in 2-4 short sentences of 3-7 words. The last
   sentence is the fact itself; the line before it may end on "..." so the voice holds a beat. No imagined scene,
   no "ask yourself", no question that restates the mystery.
-Segment 5 [{at[4]}], about {budget[4]} words. Start the timeline at once, from before the cold open ("Three days
-  earlier...", "That autumn..."). Every sentence adds a fact the viewer has not heard. End on a fact that
+Segment 5 [{at[4]}], about {budget[4]} words. Start the timeline at once, from before the cold open{"" if kit else ' ("Three days earlier...", "That autumn...")'}.
+  Every sentence adds a fact the viewer has not heard. End on a fact that
   raises a new, small question. Never "coming up", "stay with me", "later" or a promise.
 Never in chapter 1: a greeting, the channel, subscribe, a list of chapters, gore or wound detail, hype words
 (terrifying, horrifying, chilling, disturbing, scariest, you won't believe), the solution of the mystery.''']
     if raised:
         lines.append(f'Raise these questions without answering them: {quoted(raised)}.')
-    lines.append(fear_examples(plan))
+    if not kit:
+        lines.append(fear_examples(plan))
     return '\n'.join(lines)
 
 
@@ -1604,8 +1610,9 @@
                    if resolution == 'unsolved' and plan.get('tip_line') else '')
                 + (' Settle these questions with what the evidence shows, never with an invented answer: '
                    f'{quoted(still)}.' if still else '')
-                + ' The last line is about the people or the place, never "subscribe", a question to the viewer, '
-                  '"in conclusion" or "thanks for watching". The video ends right after.')
+                + (' Shape the last line by the ending_shape given below; never "subscribe", ' if plan.get('youtuber') else
+                   ' The last line is about the people or the place, never "subscribe", a question to the viewer, ')
+                + '"in conclusion" or "thanks for watching". The video ends right after.')
     else:
         if index == 1:
             begun = opening.get('back_to_start')
@@ -1633,7 +1640,7 @@
 </video_plan>
 
 Write chapter {number} of {count}: "{chapter['title']}".
-{role}
+{role}{playbook.tail(plan, index)}
 Length: {low}-{high} words in total (about {round(words / wpm * 60)} seconds read aloud).
 {split}
 - say: the narration.
@@ -1670,9 +1677,11 @@
         role = (f'This is the wrap-up, about {OUTRO_SECONDS} seconds. Do not recap or list what was covered. Answer any '
                 f'question still open{still} in one or two sentences, then give one final insight that changes how the '
                 f'viewer sees the topic.{pitched_ending(plan)} No new factual claims. Never say "in conclusion", "to sum up", "that\'s all for '
-                'today" or "thanks for watching". End with one natural sentence inviting a comment (use the pinned '
-                f'question "{plan["pinned_comment"]}") and at most one short clause inviting a subscribe, with a reason. '
-                'The video ends right after.')
+                'today" or "thanks for watching". '
+                + ('Shape the last line by the ending_shape given below. ' if plan.get('youtuber') else
+                   'End with one natural sentence inviting a comment (use the pinned '
+                   f'question "{plan["pinned_comment"]}") and at most one short clause inviting a subscribe, with a reason. ')
+                + 'The video ends right after.')
     else:
         if index == 1:
             turn, begun = opening.get('second_hook'), opening.get('rehook')
@@ -1702,7 +1711,7 @@
 </video_plan>
 
 Write chapter {number} of {count}: "{chapter['title']}".
-{role}
+{role}{playbook.tail(plan, index)}
 Length: {low}-{high} words in total (about {round(words / wpm * 60)} seconds read aloud).
 {split}
 - say: the narration.
@@ -2882,7 +2891,8 @@
 
 def write_plan(engine, niche: str, minutes: int, hot: list[dict], *, now: datetime | None = None,
                idea: dict | None = None, made=(), wpm: int = WORDS_PER_MINUTE, hook_stats: dict | None = None,
-               genre: str = 'explainer', case_file: str | None = None, check=None, pitch: dict | None = None) -> dict:
+               genre: str = 'explainer', case_file: str | None = None, check=None, pitch: dict | None = None,
+               youtuber: dict | None = None) -> dict:
     """The video plan, with one retry that tells Claude what was wrong. Sent as the router's 'plan' step.
 
     idea is the idea the video is about (from the channel's list), made the channel's earlier videos, wpm how
@@ -2895,6 +2905,8 @@
     thumbnail words, hook and held-back payoff are kept word for word (keep_pitch).
     Chill beats (fear) or wow moments (explainer) with hard problems are sent back once; the plan with fewer
     problems is used and what is left goes into plan['chill_notes']. A plan is never lost over its chill beats.
+    youtuber (optional): the playbook kit (youtuber.writer.start). The plan then also returns retention_map, and
+    plan['youtuber'] holds what every chapter request gets from it (writer.settle).
     """
     if minutes not in MINUTES:
         raise ValueError(f'minutes must be one of {MINUTES}')
@@ -2904,6 +2916,11 @@
                                hook_stats=hook_stats, genre=genre, case_file=case_file), ''
     if pitch:
         prompt += pitch_block(pitch, genre)
+    system, schema = plan_system(genre), plan_schema(genre, moods)
+    if youtuber and youtuber['plan_block']:
+        system = playbook.wire(system, youtuber['plan_block'])
+        prompt += playbook.plan_tail(youtuber)
+        schema = {**schema, 'properties': {**schema['properties'], 'retention_map': playbook.RETENTION_SCHEMA}}
     kept = []
     for attempt in (1, 2):
         # A plan kept with its chill-beat notes beats a run stopped at the hard cap (judge.Guard.may_retry).
@@ -2911,8 +2928,8 @@
             break
         # Room for the opening, the open questions and the extra ideas: a plan cut short would cost a second request.
         try:
-            data = ask(engine, plan_system(genre), prompt + note, plan_schema(genre, moods), effort='medium',
-                       max_tokens=10000, label='Long video plan', step='plan')
+            data = ask(engine, system, prompt + note, schema, effort='medium', max_tokens=10000,
+                       label='Long video plan', step='plan')
         except AIError as exc:
             if attempt == 2 and kept and over_cap(exc):
                 break
@@ -2924,6 +2941,8 @@
             continue
         if pitch:
             plan = keep_pitch(plan, pitch)
+        if youtuber:
+            plan['youtuber'] = playbook.settle(youtuber, plan, data.get('retention_map'))
         if check is not None:
             verdict = topic_verdict(check, plan)
             if not verdict.get('ok', True):
@@ -3347,7 +3366,7 @@
             if kept is not None:
                 return kept
         try:
-            data = ask(engine, chapter_system(genre), prompt + note, chapter_schema(genre, pictures), effort='medium',
+            data = ask(engine, chapter_system(genre, plan), prompt + note, chapter_schema(genre, pictures), effort='medium',
                        max_tokens=11000 if pictures else 9000, label=f'Long video chapter {index + 1}', step=step,
                        **extra)
         except AIError as exc:
@@ -3428,7 +3447,7 @@
               f'Rewrite it, fixing only these: {"; ".join(problems)}. Keep everything else as it was: the facts, their '
               'order, the segments and their beats. Return the complete chapter.')
     try:
-        data = ask(engine, chapter_system(genre), prompt, chapter_schema(genre, pictures), effort='medium',
+        data = ask(engine, chapter_system(genre, plan), prompt, chapter_schema(genre, pictures), effort='medium',
                    max_tokens=11000 if pictures else 9000, label=f'Long video chapter {index + 1} rewrite',
                    step=chapter_step(index, count), **({'model': model} if model else {}))
         new = {'title': chapter.get('title') or plan['chapters'][index]['title'],
--- a/scriptwriter.py
+++ b/scriptwriter.py
@@ -16,6 +16,7 @@
 import fearcheck
 from genre import FEAR_MOODS
 import history
+from youtuber import writer as playbook
 from seo.nlp import tag_cost
 
 log = logging.getLogger(__name__)
@@ -458,18 +459,23 @@
 
 
 def write_shorts(engine, niche: str, count: int, hot: list[dict], *, seconds: int = TARGET_SECONDS,
-                 now: datetime | None = None, made=(), genre: str = 'explainer', check=None) -> list[dict]:
+                 now: datetime | None = None, made=(), genre: str = 'explainer', check=None,
+                 youtuber: dict | None = None) -> list[dict]:
     """Ask Claude for count scripts; one retry tells it what was wrong. Raises AIError when none is usable.
 
     made lists the channel's earlier videos as 'topic | title' lines. genre 'fear' writes story shorts under the
     fear rules; anything else is an explainer, exactly as before genres existed.
     check(short, batch) -> list of problems (see repeat_check): a short with problems is sent back like one
     that failed the rules, so Claude rewrites it; batch holds the shorts already accepted from the same answer.
+    youtuber (optional): the playbook kit (youtuber.writer.shorts): its block joins the rules, its shapes the request.
     The request is the router's 'short' step (claude_ai.ROUTES), at medium effort.
     """
     genre = 'fear' if genre == 'fear' else 'explainer'
     system, schema = (SYSTEM_FEAR, SCHEMA_FEAR) if genre == 'fear' else (SYSTEM, SCHEMA)
     prompt = build_prompt(niche, count, hot, seconds, now or datetime.now(timezone.utc), made, genre)
+    if youtuber:
+        system = playbook.wire(system, youtuber['block'])
+        prompt = playbook.override(prompt) + youtuber['tail']
     note, shorts = '', []
     for attempt in (1, 2):
         data = engine.ask_json(system, prompt + note, schema, effort='medium', max_tokens=3500 * count + 2000,
--- a/autopilot.py
+++ b/autopilot.py
@@ -80,6 +80,7 @@
 from sounds import bed_for_mood, effects_for, ensure_pack, music_cues, music_family, section_moods
 from thumbs import make_long_thumbnails, make_short_cover
 from topicbank import TopicBank, TopicError
+from youtuber import gate as voice_gate, naturalness, writer as playbook
 from voice import (DEFAULT_VOICE, SAMPLE_RATE, VOICES, VoiceError, kokoro_ready, make_voice, narrate, read_wav,
                    write_wav)
 import voice as voices
@@ -1618,11 +1619,21 @@
             ledger = self._ledger()
             check = (scriptwriter.repeat_check(run['niche'], ledger, exclude_run=run['id'])
                      if ledger is not None else None)
-            scripts = write_shorts(engine, run['niche'], run['count'], hot, made=made, genre=genre_of(run), check=check)
+            kit = playbook.shorts(genre_of(run), run['niche'], run['count'], seed=run['id'],
+                                  path=self.root / 'playbook_usage.json')
+            voice_check = naturalness.short_check(kit['genre'])
+
+            def short_problems(short, batch):
+                return [*(check(short, batch) if check is not None else []), *voice_check(short, batch)]
+
+            scripts = write_shorts(engine, run['niche'], run['count'], hot, made=made, genre=genre_of(run),
+                                   check=short_problems, youtuber=kit)
+            playbook.record(run['id'], kit)
             with self.lock:
                 run['shorts'] = [{**script, 'index': index, 'status': 'waiting', 'posted': False, 'timings': {}}
                                  for index, script in enumerate(scripts, 1)]
                 run['total_steps'] = 2 + 4 * len(scripts)
+                run['youtuber'] = playbook.saved(kit)
             self._done(run, 'script', started)
             warm.result()
             sounds = pack.result()
@@ -3060,6 +3071,23 @@
             self._note(run, [f'Check before posting: {verdict["reason"]}'])
         return chapters, verdict
 
+    def _voice_gate(self, run: dict, engine, jdg, plan: dict, chapters: list[dict], case_file: str) -> list[dict]:
+        """The free voice check of the whole script (youtuber/gate.py). Only when chapters read stiff, and only when the
+        budget guard has room after everything still needed, one small call rewrites the flagged lines."""
+        result = voice_gate.run(chapters, plan, sources=case_file or None)
+        allowed = result['action'] == 'voice_fix' and (
+            jdg.allow('voice_fix') if jdg is not None else may_retry(engine, 'voice_fix'))
+        if allowed:
+            self._update(run, message='Making stiff lines sound spoken...')
+            system, prompt, schema = voice_gate.voice_fix_request(result)
+            try:
+                answer = engine.ask_json(system, prompt, schema, effort='low', max_tokens=4000,
+                                         label='Voice fix', step='voice_fix')
+                result = voice_gate.apply_voice_fix(result, plan, answer)
+            except Exception:  # noqa: BLE001 - the hard cap or no usable answer: the lines stay as written
+                log.warning('The stiff lines could not be rewritten', exc_info=True)
+        return result['chapters']
+
     def _long_script(self, run: dict, engine, hot: list, idea: dict | None, started: float, *, can_switch,
                      can_restart) -> dict:
         """Everything Claude writes for one long video, ready to voice: the plan (built on the judge's pitch), the
@@ -3097,6 +3125,9 @@
             plan_options['check'] = gate
         if pitch:
             plan_options['pitch'] = pitch
+        plan_options['youtuber'] = playbook.start(genre, niche, ' '.join(str((idea or {}).get(key) or '') for key in
+                                                                        ('topic', 'angle', 'format')), seed=run['id'],
+                                                 minutes=minutes, path=self.root / 'playbook_usage.json')
         plan = write_plan(engine, niche, minutes, hot, **plan_options)
         if fear:
             plan = self._fear_package(run, engine, plan, case_file,
@@ -3131,6 +3162,8 @@
         self._begin(run, 'script', f'Claude is writing all {count} chapters at once...')
         written = time.perf_counter()
         past = self._history_check(run)  # Every chapter is checked against every earlier video, any niche.
+        spoken = naturalness.chapter_check(plan, sources=case_file or None, retry_only=True)
+        past = combine_checks(past, spoken)
         first = combine_checks(opening_problems if opening else None, past)
 
         def checks(index: int):
@@ -3150,6 +3183,7 @@
             log.warning('The repeat check of the whole script failed', exc_info=True)
             repeats = []
         self._note(run, repeats)
+        chapters = voice_gate.run(chapters, plan)['chapters']  # free: contractions and plain words, before the judge reads
         title_options = []
         if jdg is not None:
             self._update(run, message='The script judge is reviewing the whole script...')
@@ -3164,6 +3198,8 @@
                                                checks)
             with self.lock:
                 video['fact_check'] = facts
+        # After the review and the fact check: every call that matters more has been made or refused by now.
+        chapters = self._voice_gate(run, engine, jdg, plan, chapters, case_file)
         if not title_options and (fear or jdg is not None):
             # No title candidates (the package could not be written: the budget, an error, or no judge): the
             # plan's own title is the fallback, and it must still say what viewers search for, the case's name or
@@ -3182,6 +3218,14 @@
                 raise SwitchTopic(f'its script repeated an earlier video ({exc})') from None
             raise AutopilotError(f'This script repeats an earlier video, so it was not made: {exc}. '
                                  'Choose another idea.', 409) from None
+        # The rewrites since the voice gate get its free part again: contractions, plain words, and the score.
+        voice_result = voice_gate.run(chapters, plan, sources=case_file or None)
+        chapters = voice_result['chapters']
+        self._note(run, [f'Check the voice: {note}' for note in [
+            *voice_result['notes'], *(f'chapter {row["chapter"] + 1}: {row["hint"]}' for row in voice_result['ledger'])][:6]])
+        playbook.record(run['id'], plan['youtuber'])
+        with self.lock:
+            run['youtuber'] = playbook.saved(plan['youtuber'], voice_result)
         for index, chapter in enumerate(chapters):
             # The fear lint (gore, hype, names) and the checks left after a chapter's retry: notes for the creator.
             self._note(run, [f'Check chapter {index + 1} before posting: {note}'
--- a/tests/test_model_routes.py
+++ b/tests/test_model_routes.py
@@ -113,7 +113,8 @@
                     'chapter': (OPUS, 'medium'), 'wrapup': (OPUS, 'medium'), 'idea': (OPUS, 'medium'),
                     'factcheck': (OPUS, 'medium'), 'short': (OPUS, 'medium'), 'critic': (CRITIC, 'medium'),
                     # The script picker (judge.py): Opus writes the pitches, Fable 5.2 judges them.
-                    'pitch': (OPUS, 'medium'), 'judge': (FABLE, 'medium')}
+                    'pitch': (OPUS, 'medium'), 'judge': (FABLE, 'medium'),
+                    'voice_fix': (OPUS, 'low')}  # the few stiff lines of the free voice gate
         self.assertEqual(set(expected), set(claude_ai.ROUTES))
         for step, (model, effort) in expected.items():
             with self.subTest(step=step):
@@ -223,7 +224,7 @@
         self.assertEqual(engine.summary()['by_step']['package']['fallbacks'], 1)
 
     def test_soft_cap_setting(self):
-        engine = self.engine(CLAUDE_RUN_BUDGET='0.30')
+        engine = self.engine(CLAUDE_RUN_BUDGET='0.32')
         self.assertEqual(engine.route_for('plan', effort='medium').model, OPUS)  # Fable plan projects $0.31.
         self.assertEqual(engine.route_for('opening', effort='medium').model, FABLE)  # $0.25 fits.
 
@@ -550,8 +551,8 @@
 
     def test_expected_savings_per_call(self):
         # Opus 5.5: a read costs 0.05x of $4/M; the writer pays 1.25x.
-        self.assertAlmostEqual(claude_ai.cache_read_saving('chapter', OPUS), 5000 * 4 * 0.95 / 1e6)
-        self.assertAlmostEqual(claude_ai.cache_write_premium('chapter', OPUS), 5000 * 4 * 1.2 / 1e6)
+        self.assertAlmostEqual(claude_ai.cache_read_saving('chapter', OPUS), (5000 + claude_ai.PLAYBOOK_PREFIX) * 4 * 0.95 / 1e6)
+        self.assertAlmostEqual(claude_ai.cache_write_premium('chapter', OPUS), (5000 + claude_ai.PLAYBOOK_PREFIX) * 4 * 1.2 / 1e6)
         self.assertEqual(claude_ai.cache_read_saving('plan', OPUS), 0.0)
 
 
@@ -580,7 +581,9 @@
     def test_estimates_match_the_first_real_long_video(self):
         for step, (effort, real) in self.REAL_RUN.items():
             with self.subTest(step=step):
-                self.assertAlmostEqual(claude_ai.projected_cost(step, OPUS, effort), real, delta=0.002)
+                more, out = claude_ai.PLAYBOOK_TOKENS.get(step, (0, 0))  # added since that run
+                added = (more * 4 + out * claude_ai.EFFORT_OUTPUT_SCALE[effort] * 20) / 1e6
+                self.assertAlmostEqual(claude_ai.projected_cost(step, OPUS, effort) - added, real, delta=0.002)
 
     def test_the_full_route_table_no_longer_fits_the_soft_cap_so_the_guard_decides(self):
         # Every step on its routed model (Fable openings and package, the plan at 'high') would cost more than the
--- a/tests/test_judge.py
+++ b/tests/test_judge.py
@@ -1346,7 +1346,12 @@
         if fast:
             env['JUDGE_FAST'] = '1'
         sdk = SimSDK(self)
+        # At 20 minutes the playbook block is short (youtuber.writer.LIGHT_MINUTES): about 1,000 tokens, none in the plan.
+        light = minutes >= 20
+        steps = {'plan': (9000, 17700), 'opening': (8280, 5100), 'chapter': (8045, 4250), 'wrapup': (7050, 1900)}
         with patch.dict(os.environ, env), patch.object(claude_ai, '_sdk_client', return_value=sdk), \
+                patch.dict(claude_ai.STEP_TOKENS, steps if light else {}), \
+                patch.dict(claude_ai.PREFIX_CACHE_TOKENS, dict.fromkeys(claude_ai.CACHED_STEPS, 6000) if light else {}), \
                 patch.object(claude_ai, '_fast_rejected', set()):
             engine = claude_ai.ClaudeEngine(max_parallel=2, kind='long')
             jdg = judge.Judge(engine, 'fear', {'case_file': 'case ' * 2400, 'recent_titles': ['Older | title'] * 20},
--- a/tests/test_autopilot_fear.py
+++ b/tests/test_autopilot_fear.py
@@ -258,12 +258,15 @@
                           'region': 'Flannan Isles, Outer Hebrides, Scotland', 'wiki_title': WIKI_TITLE})
         self.assertEqual(self.bank.case_asked, [WIKI_TITLE])
         [asked] = self.engine.plan_requests()  # A clean package: no second plan.
-        self.assertEqual(asked['system'], longform.plan_system('fear'))
-        self.assertEqual(asked['schema'], longform.plan_schema('fear'))
+        self.assertIn('<youtuber>', asked['system'])  # the playbook block at the end of the fear plan's own rules
+        self.assertIn('retention_map', asked['schema']['properties'])
+        self.assertEqual({**asked['schema'], 'properties': {k: v for k, v in asked['schema']['properties'].items()
+                                                            if k != 'retention_map'}}, longform.plan_schema('fear'))
         self.assertIn(f'<case_file source="Wikipedia: {WIKI_TITLE}">\n{CASE_TEXT}\n</case_file>', asked['prompt'])
         chapters = [row for row in self.engine.asked if row['options']['label'].startswith('Long video chapter')]
         self.assertTrue(chapters)
-        self.assertTrue(all(row['system'] == longform.chapter_system('fear') for row in chapters))
+        self.assertEqual(len({row['system'] for row in chapters}), 1)  # one cached prefix
+        self.assertIn('<youtuber>', chapters[0]['system'])
         # Its new ideas are fear ideas: they wait for the idea list's safety check.
         self.assertEqual(self.bank.added, [{'niche': 'ghost stories', 'count': 2, 'source': 'plan', 'genre': 'fear'}])
 
--- /dev/null
+++ b/tests/test_youtuber_wiring.py
@@ -0,0 +1,92 @@
+"""The playbook wired into the writer prompts (youtuber/INTEGRATION.md). Offline: no Claude call is made."""
+from types import SimpleNamespace
+import unittest
+
+import autopilot
+import claude_ai
+import judge
+import longform
+import scriptwriter
+from youtuber import gate, writer
+
+
+def plan(genre='fear', count=7):
+    return {'genre': genre, 'title': 'The light on Gallow Ness', 'keyword': 'Gallow Ness light', 'promise': 'What the log shows',
+            'topic': 'an island keeper', 'resolution': 'unsolved', 'pinned_comment': 'What do you make of the log?',
+            'opening': {'hook_type': 'anomaly', 'hook_line': 'The lamp was burning, and nobody was there.'},
+            'chapters': [{'title': f'Part {n}', 'summary': 's', 'beats': ['b']} for n in range(1, count + 1)],
+            'open_loops': [{'question': 'Who lit the lamp?', 'opened_in': 1, 'paid_in': 5}]}
+
+
+def with_kit(genre='fear'):
+    out = plan(genre)
+    kit = writer.start(genre, 'unsolved mysteries' if genre == 'fear' else 'science facts', seed='run1')
+    return {**out, 'youtuber': writer.settle(kit, out, None)}
+
+
+class WiringTests(unittest.TestCase):
+    def test_every_override_still_finds_its_sentence(self):
+        """A prompt edited since: update the pair in youtuber/writer.py OVERRIDES, or drop it."""
+        texts = '\n'.join((longform.FEAR_CHAPTER_SYSTEM, longform.CHAPTER_SYSTEM, longform.FEAR_PLAN_SYSTEM,
+                           scriptwriter.SYSTEM_FEAR, scriptwriter.SYSTEM))
+        for old, _ in writer.OVERRIDES:
+            self.assertIn(old, texts)
+
+    def test_without_the_kit_nothing_changes(self):
+        for genre in ('fear', 'explainer'):
+            self.assertEqual(longform.chapter_system(genre), longform.chapter_system(genre, plan(genre)))
+            self.assertNotIn('<youtuber>', longform.chapter_system(genre))
+
+    def test_every_chapter_shares_one_cached_prefix(self):
+        for genre in ('fear', 'explainer'):
+            made = with_kit(genre)
+            system = longform.chapter_system(genre, made)
+            self.assertEqual(system.count('</youtuber>'), 1)
+            self.assertNotIn(longform.SPOKEN_STYLE, system)
+            prompts = [longform.chapter_prompt(made, index, 200) for index in range(7)]
+            self.assertEqual(len({p.split(claude_ai.CACHE_PREFIX_END)[0] for p in prompts}), 1)
+            self.assertIn('Leave the hook by hook_exit', prompts[0].split(claude_ai.CACHE_PREFIX_END)[1])
+            self.assertIn('ending_shape', prompts[-1].split(claude_ai.CACHE_PREFIX_END)[1])
+            self.assertNotIn('inviting a subscribe', prompts[-1])
+
+    def test_the_fear_opening_drops_the_old_examples(self):
+        self.assertIn('never reuse them', longform.chapter_prompt(plan(), 0, 260))
+        self.assertNotIn('never reuse them', longform.chapter_prompt(with_kit(), 0, 260))
+
+    def test_the_voice_fix_never_takes_the_review_or_a_judge_gate(self):
+        order = judge.CUT_ORDER
+        self.assertLess(order.index('voice_fix'), order.index('review'))
+        self.assertGreater(order.index('voice_fix'), order.index('rewrite'))
+        self.assertLess(claude_ai.projected_cost('voice_fix', claude_ai.MODEL, 'low'), 0.04)
+        self.assertLess(gate.EST_USD, 0.04)
+
+    def test_the_voice_gate_asks_once_and_keeps_the_better_lines(self):
+        made = with_kit()
+        stiff = ['It was reported that the lamp was not extinguished.', 'The door was found to be secured from within.',
+                 'The record shows that the vessel was subsequently located.', 'An inquiry was conducted by the board.',
+                 'It should be noted that the log was found to be complete.', 'The keeper was not located by the searchers.',
+                 'The island was searched by the relief crew.', 'No explanation was provided by the authorities.'] * 2
+        chapters = [{'title': f'Part {n}', 'segments': [{'lines': list(stiff)}]} for n in range(1, 8)]
+        asked = []
+
+        class Engine:
+            def ask_json(self, system, prompt, schema, **options):
+                asked.append(options['step'])
+                return {'lines': []}
+
+        class Judge:
+            def __init__(self, room):
+                self.room = room
+
+            def allow(self, item):
+                return self.room
+
+        service = SimpleNamespace(_update=lambda run, **more: None)
+        for room, calls in ((False, 0), (True, 1)):
+            asked.clear()
+            out = autopilot.AutopilotService._voice_gate(service, {}, Engine(), Judge(room), made, chapters, '')
+            self.assertEqual((len(asked), len(out)), (calls, 7))
+
+
+if __name__ == '__main__':
+    unittest.main()
```
