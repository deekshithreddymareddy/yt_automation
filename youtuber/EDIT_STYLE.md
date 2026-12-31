# The Edit and Sound Playbook (yt_shorts)

Version 2026-12-22.2 (reviewed: rationing, real-picture supply, host and dread numbers corrected). This is the edit and sound half of the YouTuber. `BIBLE.md` says how the script is written;
this file says how it is cut, shown and mixed, so the two agree. The numbers live in `edit_style.json` (one resolved
style per genre key of `genres.json`). The code changes that make the edit obey them are in `EDIT_HOOKS.md`.
Nothing here has been wired into the code yet.

## 0. How to read this

**What "real" means.** The video should feel like a skilled human creator made it: motivated cuts, the right picture
on the right word, real evidence shown properly, a voice in a room, music that breathes. It does not mean claiming
to be a human or copying one creator. YouTube's altered or synthetic disclosure stays on for every video (HN1), and
only techniques are learned: no creator's footage, script, voice, name or look is copied (HN5).

**Evidence tags** (the same letters as `BIBLE.md`, plus E):

- **[O]** an official platform page or policy.
- **[R]** peer-reviewed research or a published standard.
- **[E]** a named working editor or filmmaker, quoted.
- **[P]** practitioner or vendor guidance. A heuristic, often with no data behind it.
- **[M]** measured on our own first video (Dyatlov Pass, run 34a0f272, `long1.mp4`) or read from our code.
- **[H]** a house value derived from the above. A starting value to tune on rendered frames and by ear.

**How strong is this?** There is no public, rigorous data set of what good YouTube editors do. The solid parts are
the film-perception research, the subtitle standards, one listening study on speech against music, YouTube's own
pages and a few quotes from working editors. Most cut-rate and hold numbers on the web come from tool vendors.
Every [H] number must be judged on rendered frames and by ear before it becomes a hard gate (owner's rule: judge
frames, not counts). Section 26 lists what could not be sourced.

**Rule ids** are stable (`SL3`, `TX3`): `edit_style.json` names them in `_rule` and `EDIT_HOOKS.md` cites them.
Source keys in capitals (AUD, OV-PACE) are listed in section 27.

**Fear first.** Every rule is written for fear, true crime and mystery long videos. Section 24 gives the switches
for every other genre. Section 22 covers Shorts.

## 1. What made the first video read as a machine [M]

The average pace was fine. The regularity gave it away.

| Measure | First video | Target | Rule |
|---|---|---|---|
| Median shot | 4.3 s | 3.8-5.0 s | SL1 |
| Cuts that land on a sentence start | 93% (116 of 125 shots are exactly one sentence) | 45-65% | CT1 |
| Cuts placed on a phrase or key word inside a sentence | 0 | about a third of cuts | CT5 |
| Shots under 2 s | 1.6% | 6-16% | SL1, SL6 |
| Longest shot | 18.8 s; 26% of the runtime sits in holds of 8 s or more | 12 s cap; 18% at most in fear, and only chosen holds | HD2, HD3 |
| First shot | 7.0 s | 4 s at most | SL3 |
| Cuts per minute, by chapter | 10.9-14.3, the same everywhere | follows tension | SL2, SL4 |
| Camera moves on stills | push in, pull out, by turns, one speed, chosen by sentence number | chosen by meaning | MV4, MV5 |
| Picture sources | AI stills 86% of picture time, a run of 10, 110 s with nothing real; 2 real archive pictures in all | AI one third at most; enough real pictures found before the script is final | BR8, BR11 |
| Same picture shown again | 17 pairs (one forest 5 times in 64 s) | 0 | DD1 |
| Wrong stock | ski resort, road with a car, forest road: all three named in the clip's own tags | vetoed | BR3 |
| Date and name labels | 9 of 15 before their sentence, 5 gone before it is said | on the word | TX3 |
| Host | corner box on 80% of the video; full frame as a fallback for failed pictures | 12-35% in 4-9 visits; full frame at chosen moments | HO1-HO3 |
| Formats | one (AI still, host box, captions) for ten minutes | a change every 45-90 s | PI1 |
| Captions | 22 cues under 0.6 s, 21 one-word leftovers | none | CP3 |
| Music under the voice | 18.6 dB under, 88% of its energy below 300 Hz; dips fall to -45 dBFS | 12-14 LU under; never a dropout | MU2, MU6 |
| Sound effects | 7 audible in ten minutes, 6 of them one clipped swell; no sound from any picture | ambience plus rationed accents | FX1, FX3, FX5 |
| Pauses between sentences | 91% are exactly 0.50, 0.65 or 0.85 s | varied | VO10 |
| Loudness, peak | -14.6 LUFS, -1.4 dBTP | on target already | MA1, MA2 |

A prototype of the cut planner (`EDIT_HOOKS.md` H1) run on the first video's own timing reached: 136-144 shots,
median 4.3-4.5 s, 13-16% of shots under 2 s, 57-59% of cuts at a sentence start, first shot 3.9 s, no shot over
8.2 s, and neighbouring shot lengths correlated at 0.45 (was 0.01). That shows the targets below can be met together
on a real script. It does not show they raise retention. (It ran with the first pace numbers: dread at 6-9 cuts a
minute, bursts every 2-3 minutes and a burst before every reveal. Run it again with the numbers below.)

---

## 2. Shot length follows the script's tension (SL)

The script already marks tension: each segment has a beat (`calm`, `tension`, `reveal`), the plan has chill beats,
and chapter 1 has a planned hook and turn. The edit reads those marks instead of using one shot length.

| ID | Rule | Why | Source |
|---|---|---|---|
| SL1 | **Distribution for a fear long video:** median shot 3.8-5.0 s, 25th percentile 2.3-3.6 s, 75th 5.0-6.5 s, 6-16% of shots under 2 s, at most 1% of shots 12 s or longer, at most 18% of the runtime in holds of 8 s or more (25% in ghost stories, 10% in explainers). Explainers: median 3.2-4.5 s, 10-20% under 2 s. | A reference set of 33 narrated long videos (4,412 scenes) has a median of 3.6 s, 18% under 2 s and 1.3% at 12 s or more. Documentary storytelling sits at 4-7 s. Ours had no short shots and too many dead holds. | [P] OV-PACE (one vendor's users; describes practice, not cause); [M]; [H] fear values |
| SL2 | **Pace by section.** Hook (chapter 1 to its turn, or 30 s): 16-22 cuts a minute. Set-up and backstory (`calm` early in a chapter, chapters 1-2): 12-16. Investigation and evidence (other `calm`): 9-13. Dread (`tension`): 7-10 (ghost stories 6-9), with something changing inside each long shot. A `reveal` or chill beat gets the reveal treatment (section 11). | Pace is how the edit tells the viewer what matters. Ours cut every chapter at 11-14 a minute, so the hook, the turn and the strongest reveal looked like any other line. | [E] AUD ("macro pacing is everything"); [P] AIR (start tight, widen in the middle, bursts later); [H] numbers |
| SL3 | **The opening is faster.** First shot 4 s at most. First 30 s: median 3.5 s at most, no shot over 5 s. | The first 30 s decide the intro retention figure. In the reference set 22 of 33 videos opened about 0.5 s per scene faster. Ours opened on a 7.0 s still. | [P] OV-PACE; [O] YT-RET; BIBLE H7 |
| SL4 | **The video has a shape.** The fastest minute has at least 1.5 times the cuts of the slowest, and the fast minutes are the hook, the lists and the run-ups to reveals. | A flat cut rate is a tell of automation. Ours was 9-14 with no link to the story. | [M]; [H] (the prototype reached 1.55-1.82) |
| SL5 | **Lengths come in waves, never equal parts.** Plan length per beat (a run of 3-8 shots sharing a tempo), vary it in a slow wave of 30-45 s by 20%, then jitter 8%. Lag-1 autocorrelation of shot length 0.15 or more. Never three neighbours within 10% of each other unless they are a burst. Never divide a span into equal parts. | In 150 films shot lengths are correlated with their neighbours, in a pattern the authors link to how attention fluctuates. Ours was 0.01: random around one value. | [R] CUT10, CUT18; [H] thresholds |
| SL6 | **A burst is rare:** 4-8 quick shots of 0.6-1.5 s (0.8 s at least on a real picture), then calm. In fear one every 3-5 minutes, 3 in 10 minutes at most, out of the budget (PI7); explainers one every 2-3 minutes. Only on a list ("rockets, nuclear tests, spies"), a recap, or the run-up to one reveal. Each burst shot is a different picture or a clearly different framing. No real person and no page goes in a burst: they are promised 2.5 and 3.5 s (HD7). | Contrast keeps attention; a burst with no reason is noise. Ours had none. | [P] AIR; [H] |
| SL7 | **Do not chase speed.** Fear holds longer than action on purpose: dread is one chosen long shot with something slowly changing in it, inside normal pace. | MrBeast, March 2024: "slowed down our videos... let scenes breathe"; cuts counted at 38 a minute in an older video against 23 in a newer one. Hillier-Smith: rushing "develops insecurity and lack of trust in the audience". | [E] BEAST, HHS |
| SL8 | **Every cut has a job, and there is no dead air.** A shot that does not say where the story is going, how it flows or how to feel is removed. Any pause over 1.0 s has something alive in it: a move, the bed, room tone. Silence over a still is a planned beat of 1.5 s at most (up to 2.6 s after the strongest payoff, RV6). | Two seconds with no movement and no sound reads as the video being over. | [E] MURCH, HHS; [P] AIR |

## 3. Where the cut lands (CT)

| ID | Rule | Why | Source |
|---|---|---|---|
| CT1 | **Cut on meaning, not on the full stop.** 45-65% of cuts at a sentence start (counted as within -0.6 to +0.25 s of a sentence's first word); the rest on a clause boundary or a key word inside a sentence. | "The punctuation does not decide the cut. The meaning does." One picture per sentence, every time, is the first thing that read as a machine. | [P] OV-PACE; [M] 93%; [H] share |
| CT2 | **Split long, merge short.** A sentence over 12 words or 4.5 s gets at least 2 pictures, split where its subject changes; not in a dread passage or a planned hold, where one picture may carry it (HD8). A sentence under 5 words or 1.8 s stays on the previous picture when it is about the same thing ("Minus thirty, in a storm."). | A long line named several things over one frozen picture (a 14 s quote on one still); short lines flashed a new picture for no reason. | [H] from CT1 and SL1; [M] |
| CT3 | **Never inside a word.** A cut sits in a gap between words of at least 40 ms, or on a word's first frame. Prefer the gap after a comma or before a noun. | "Cut on a breath, not mid-word." Equal division of a span lands anywhere. The app's word times are estimates (a line's words spread over its length), so an inner cut must be moved to a quiet moment in the audio: one lies within 0.25 s in 92-100% of cases. | [P] AIR; [M] code divides spans equally (`longedit.chapter_scenes`); [M] `EDIT_HOOKS.md` H1 |
| CT4 | **Show and tell at the same time.** The picture of a named thing is on screen when its word is spoken: up to 0.5 s early, never more than 0.3 s late. | "Viewers process information better if you show and tell the same thing in the same way at the same time." | [E] VM-SOUND; [H] tolerance |
| CT5 | **Mix three timings.** (a) On the line: the picture changes 2-4 frames before the first word. (b) On the phrase: the cut lands on a clause or key word inside the sentence. (c) Picture leads: the new picture arrives 0.3-0.6 s early in a pause of 0.75 s or more and the voice then explains it; at most a quarter of sentence cuts, best for a new place or a reveal. | One fixed lead of 0.08 s before every sentence made the whole film tick. | [M]; [E] VM-SOUND (split edits at topic changes); [H] |
| CT6 | **J and L cuts with the picture's own sound.** A scene's ambience starts 6-12 frames before its picture and tails 6-15 frames after it. At a chapter change the new music cue or first words lead the picture. | Narration is continuous, so the overlap is between picture and ambience or music. It hides the join. | [P] CAPCUT, EPI-JL; [E] VM-SOUND |
| CT7 | **Cuts hide in motion and unbroken sound.** The incoming shot is already moving on its first frame, and voice, music or room tone runs across every cut. | A quarter to a third of cuts went unnoticed when they coincided with motion; the effect mostly disappears without audio. | [R] SMITH (abstracts read) |
| CT8 | **A new framing of the same picture is a clear size change.** Scale ratio 1.3 or more between consecutive framings (wide to close), and the subject stays within about 10% of its screen position across any cut. | A small re-frame reads as a glitch: ours had one at 6:17, a pop in the middle of a hold. | [P] AIR; [E] MURCH (eye-trace); [M] |
| CT9 | **Open each chapter with three shots:** wide (where), medium (who or what), detail. Establish the place as early as possible. | "One won't burn, two might, three will catch." | [E] AUD |
| CT10 | **Respect the script's pauses.** No cut inside a "..." pause: the picture holds through it and the cut, if any, lands with the reveal. No cut for 0.4 s after a spoken question. | The writer uses "..." as a held breath before a reveal of 6 words or fewer (BIBLE section 8). Cutting in the breath throws it away. | BIBLE 8; [H] |

## 4. When to hold (HD)

| ID | Rule | Why | Source |
|---|---|---|---|
| HD1 | **Hold by job.** Impact insert 0.5-1.5 s; object or action 1.5-3 s; ordinary b-roll 2-5 s; establishing shot 2-6 s; photograph 3-8 s; emotional shot 4-8 s; chart or map 5-12 s; document or evidence as long as it takes to inspect. | "Hold the visual until the viewer has extracted the information it was meant to convey." | [P] OV-BROLL |
| HD2 | **A long hold needs a reason code.** Without one the cap is 6 s for an AI still and 8 s for stock, a real photo or the host. With one (`reveal`, `evidence`, `document`, `quote`, `map`, `timeline`, `grief`, `dread`) the cap is that reason's, 12 s at most. `dread`: 10 s for a real photo or moving stock, 8 s for an AI still, with a change inside from 4.5 s. A shot is never held because another asset is missing. | Signs a shot is too long: "nothing inside it changes, the narration has moved on, or it's held only because another asset is missing". Ours were the third case. | [P] OV-BROLL, OV-PACE (8-12 s is 6.6% of scenes, 12 s or more 1.3%); [H] caps |
| HD3 | **Inside any hold over 6 s something changes every 4-5 s:** a second stage of the move, a tighter framing, a label on its word, a map step. No single framing lasts over 12 s. | Ours: the camera stopped travelling at 5 s, so an 18.8 s still changed 2.3% in total and read as frozen. | [M]; [E] AUD (adds a push to static shots); [H] |
| HD4 | **A strong real photo may stand still:** at most 1 picture in 8, real photos only, 3-6 s. | "What's gained by moving on that image? If it's a powerful image, I wouldn't mess around with it." | [E] BURNS (Jim Douglas, via Poynter) |
| HD5 | **A long quote is not one picture.** A quote over 6 s becomes a quote card (TX9) plus 2-3 framings of the speaker's real photo. | The 19 s Yudin still. A photo can be cut as "a medium, a close, a pan, a tilt, a reveal". | [E] BURNS; [M] |
| HD6 | **Hold on the feeling.** After a payoff line stay on the picture 0.8-1.5 s past the last word. Do not cut on the full stop. | An editor will "hang on a subject as long as I can" so the viewer feels it. | [E] AUD; [P] AIR |
| HD7 | **Real people and pages get time.** A real person's photo 2.5 s at least, a page 3.5 s at least (already in the code as `REAL_MIN`). | A face or a page shown for a second cannot be taken in. | [M] code; [P] OV-BROLL |
| HD8 | **Slow dread is planned, not left over.** In a fear video at least 2 chosen holds of 8-10 s per 10 minutes, on a real or moving picture, inside dread passages. | With an 8 s cap and every long sentence split, dread was chopped back to the ordinary 4-6 s beat: the flat rhythm this file is against. | [H]; SL7 |

## 5. Motion on every still (MV)

The presenter look's moves were not too slow: the measured median was 1.5% a second. The faults were that every
still moved the same way (in, out, in, out), at one constant speed, toward nothing, and that travel stopped at 5 s.
No source gives a percent-per-second figure for a Ken Burns move; the speeds below are house values.

| ID | Rule | Why | Source |
|---|---|---|---|
| MV1 | **Everything moves.** Every still and every locked-off stock clip has a move. At most 1 in 8 shots is static, and only by choice (HD4). | 7 of 15 stock clips were locked off and got no move: the "video" shots were the only static pictures in the film. | [M]; [E] AUD |
| MV2 | **Speed by role.** Ordinary still 1.0-1.8% of scale a second. Dread or grief hold 0.5-1.0%. Shot under 3 s: 2-3%. A real person's photo 0.4-0.8%. Never over 4% outside a zoom punch. Vary the speed by 25% from shot to shot. | "An 8-10 second clip for a subtle zoom works better than a quick 2-second dash"; a Frontline editor pushes static shots "roughly 10-30%" in all. | [P] VIDIO; [E] AUD; [H] |
| MV3 | **Total travel.** 4-8% on a 3-5 s shot, 8-15% on a 6-10 s shot, never over 30%. Pans and tilts 2-5% of the frame width a second, 20% in all. Film stills from a picture at least 1.2 times the frame (2 times for ffmpeg `zoompan`), so a push never shows pixels or judders. | Avoid extreme zooms; the code already oversizes stills for this reason. | [P] VIDIO; [M] code; [H] |
| MV4 | **Never the same move twice in a row.** The same move and direction is never on two consecutive stills. Over a chapter roughly 50% push in, 22% pull out, 17% pan, 11% tilt. Not a fixed rotation. Standing still is never drawn by chance: it is a choice for a strong real photo (HD4). | Repeating one pan-and-zoom on still after still distracts; ours alternated in and out by sentence number. | [P] KB-IMOVIE; [M]; [H] mix |
| MV5 | **Every move has a motive.** Push toward the thing being named: the zoom's anchor is that thing, not the frame centre. Pull out for scale, isolation, emptiness. Pan along travel or reading direction. Tilt up to a height, down into a depth. Fall back to MV4's mix only when the line gives no motive. | "Any movement... if it doesn't have meaning, it doesn't have a place." "You give emphasis to the detail you choose to begin your zoom on." | [E] BURNS |
| MV6 | **Easing.** A shot under 5 s drifts at constant speed and is already moving on its first frame and still moving on its last. A hold of 6 s or more eases out and settles on the detail in its last second. Never ease in from a dead stop after a cut. | CT7: cuts hide in motion. A settle gives a long hold an ending. | [R] SMITH; [P] ADOBE-KB; [H] |
| MV7 | **Long holds get a second stage.** Travel is set by speed times time, not by a fixed reach. At about 4.5 s a long hold either changes direction toward a second detail or cuts to a tighter framing (CT8). | HD3. In the code, `Still.reach = min(1, seconds / 5)` freezes every long hold. | [M] |
| MV8 | **Never push into a face.** A real person's photo gets a slow drift toward the middle of the group, never a zoom into the eyes. | Victims are shown plainly and steadily. | [P] OVC (ethics codes); [M] code already does this for archive stills |
| MV9 | **Stock clips are not stills.** No added zoom on a clip whose camera already moves. A locked-off clip gets a 1.0-1.5% a second push. Trim the first 0.5 s. A clip under 1.5 s of usable length is not used. | Camera bumps at the head; double motion looks floaty, and "floaty perfect camera moves" are a named AI tell. | [P] NFS; [P] OPUS-SLOP; [M] |
| MV10 | **Zoom punch: rare in long fear.** A jump of 8-15% on the first frame of a key word, released by a cut. On the host in full frame only, at most one a minute, never two holds in a row. For dread use the slow creep instead. | A zoom the viewer notices is the usual failure. In fear it reads as a jump scare. | [P] TELLA; [P] VM-JUMP; [H] |

## 6. B-roll that matches the exact noun (BR)

| ID | Rule | Why | Source |
|---|---|---|---|
| BR1 | **Every shot has a stated job:** `shows_noun`, `evidence`, `place`, `time`, `feeling`, `host`. The job is written into the shot list. | "Remove a shot if you can't state its job." | [P] OV-BROLL |
| BR2 | **Specific, not generic.** A named thing is shown as that thing (the 1959 ridge tent, not "a tent"). Search stock for the exact situation. A clip that would fit ten other lines of the script is rejected. | Generic footage "could fit almost any sentence"; "endless rainy forest shots are filler". | [P] OV-BROLL, ASYNC |
| BR3 | **State, count, era and place must match the line,** and a historical or remote story vetoes modern things: roads, cars, headlights, street lamps, power lines, ski lifts and resorts, apartment blocks, tourists, modern clothing. The clip library's own tags are checked first. | All three wrong-content stock clips in the first video named the fault in their tags ("ski resort, ski slope, ski lift, Alps", "winding-road, road, vehicle, headlight", "road, car, driving"). Their fit scores did not separate them from good clips. | [M] shots1.json; [E] VM-SOUND |
| BR4 | **A wrong picture is worse than a held right one.** When nothing fits: hold the last fitting picture up to its cap, then show a new framing of the nearest fitting real picture, then a map or the document, then the host if it is one of his moments. Never a keyword match, never the host as a patch. | One test found retention rose at b-roll only when it directly illustrated the words. YouTube lists videos that "stitch together unrelated or inconsistent AI clips" as off-putting. | [P] OPUS-BROLL (search summary); [O] via TC-2026 |
| BR5 | **AI never fakes evidence or text.** Any picture that should carry writing is a real scan or text set by the editor. An AI picture with letter-like shapes is rejected. | "Don't use AI to fake evidence." Gibberish text is one of the most recognised AI tells (our "KOOAT" box). | [P] OV-BROLL, OPUS-SLOP; [M] |
| BR6 | **AI fill is fragments, not faces.** Objects, places, weather, hands, backs, far silhouettes. No faces in focus, no crowds, no modern objects. Never an AI face under a real person's name. | The documentary convention for re-enactment shows fragments so the viewer knows it is a suggestion, not a record. Ours named an AI face "Igor Dyatlov". | [P] REENACT; [O] YT-AI; [M] |
| BR7 | **Progress one picture instead of adding a weak one.** A crop, a push to a new detail or a map step counts as a visual change. One strong real photo can give up to three shots: wide, medium, close. | A photo is treated "in much the same way that a filmmaker would a long shot". It also eases the shortage of real pictures (2 of 115). | [E] BURNS; [P] OV-BROLL |
| BR8 | **Real first.** Order: real archive, real stock, map or graphic, AI fill. AI pictures fill at most a third of the picture time; real material is at least 40% of screen time in a true story; at most 4 AI pictures or 20 s in a row; no stretch over 45 s with nothing real. In fear, history and biography the real share is split: archive photos, documents and real-data maps at least 25% of screen time, stock at most 40%. **Hard limits:** AI over 45%, a run over 4 pictures or 20 s, or 60 s with nothing real fails the edit check. | Owner's rule. A channel of synthetic pictures over a synthetic voice matches what YouTube calls mass production. Stock snow is real footage but no evidence, so it cannot fill the whole real share. Ours: 86% AI, a run of 10, 110 s with nothing real, archive 1.5% of the screen time. | Owner; [O] YT-SPAM, YT-MON; [M]; [H] 40% and 45 s |
| BR9 | **Do not cover every sentence, and pair pictures for meaning.** Several sentences can share one visual beat. Two pictures side by side say a third thing; the pairing must be neither baffling nor obvious. | "Every image has two values." | [P] OV-BROLL; [E] AUD |
| BR10 | **The promise is on screen early.** The object the title and thumbnail promise (the plan's `promise_words`) is shown, as itself, within the first 30 s. | A mismatch between title, thumbnail and the first 30 s is the top cause of early drop-off. | [O] YT-RET; BIBLE H3 |
| BR11 | **Count the real pictures before the script is final.** A 10-minute true story needs 12 distinct, story-specific real assets (photos of the people or the place, scans, newspaper pages, real-data maps). With 6-11, make it shorter (8 minutes, never under 6). With fewer than 6, take another topic. Stock and AI do not count. Longer videos need more in proportion. | The share limits cannot be met by editing if the pictures do not exist: 12 assets at up to 3 framings of about 4.5 s are 160 s, just over a quarter of 10 minutes. The first video had 2. A viewer judges this before noticing any cut. | [M]; [H] counts |

## 7. Duplicates (DD)

| ID | Rule | Why | Source |
|---|---|---|---|
| DD1 | **The same picture never appears twice.** Same picture = difference hash (8x8) within 2 bits, or within 20 bits at 16x16. The one exception is a planned callback (SC4), once. | A repeated picture is noticed at once. Calibrated on the first video: all 17 same-picture pairs were within 2 bits even under different camera moves; no unrelated pair was closer than 3. | [M] calibration (`proto/calib_dedupe.py`) |
| DD2 | **Look-alikes are kept apart.** Look-alike = correlation 0.86 or more between 28x14 grey thumbnails of the two pictures. They are at least 60 s apart, never in the same chapter, at most 2 pairs a video. | The 8x8 hash cannot find look-alikes (it catches 5-25% of them and flags hundreds of unrelated snow pictures); the thumbnail correlation can. | [M] calibration; [H] limits |
| DD3 | **A stock clip is used once.** A second use needs a new in-point and 60 s between. | Same reason. | [H] |
| DD4 | **The shot list tells the truth.** It records each picture's hash and source, so a re-used picture saved under a new file name still shows as a repeat. | `shots1.json` listed 113 different names while 17 pairs were the same image. | [M] |
| DD5 | **Across videos too.** No picture, bed set, card design order or opening format is repeated on consecutive uploads. | YouTube's mass-production example is "the exact same background music and repetitive AI generated imagery across many videos". | [O] YT-SPAM, YT-MON |

## 8. The host: full frame, corner box, absent (HO)

Public advice is written for talking-head videos. Ours is narration-led with a masked host, so he is the seasoning,
not the meal. No source covers that format; HO2-HO8 are house rules to A/B on retention.

| ID | Rule | Why | Source |
|---|---|---|---|
| HO1 | **Full frame at the moments a person would look at you,** chosen from: the first line that addresses the viewer (inside the first 30 s), a chapter's first sentence when its re-hook is a question or speaks to the viewer (half the chapters at most, never two in a row), a signpost ("now here's the thing"), a rhetorical question to the viewer, a verdict or opinion, the question before a reveal, the one mid-video ask, the sign-off. This is a list to choose from, not a list to fill: 6-10 turns in 10 minutes. | Cut back to the face "for the punchline, the promise and the ask". If he opens every chapter, every chapter opens the same; the other chapters open on their own device (SC7). | [P] 1OF10; BIBLE 2, 4; [H] |
| HO2 | **A full-frame turn is 3-4.9 s, inside one clip.** Up to 8 s only when it cuts to a second clip and size at a sentence boundary (HO5). It starts and ends on a sentence boundary; all turns together are 5-10% of the runtime. He is never the patch for a missing picture (BR4). | "End the sound-bite on the close-up." His clips are 4.97 s long, so an 8 s turn on one clip has to loop or freeze. Ours: 6 of his 12 turns were failed pictures. The run guard added on 21 December still uses him as its last resort (`EDIT_HOOKS.md` H8c). | [E] AUD; [M]; [H] |
| HO3 | **Corner box: he visits, he does not live there.** In fear 12-35% of the time (explainers 20-45%), in 4-9 visits of 8-25 s, never over 25 s without a break, in and out on a cut. Off when the picture is the evidence (real documents, maps, timelines, quote cards, real photos of people, reveal and dread holds, the end bed). The share can never pass what his clips cover: (clips x 4.97 s x 4 plays - his full-frame seconds) / runtime. | A masked figure that never reacts to the words, in a corner for most of the film, is the clearest avatar-channel cue. With today's 7 fear clips the ceiling is 139 s of him in all, so with 45 s of full frame about 16% of 10 minutes is left for the box. Aim over 25% only with 18 or more distinct fear clips. | [M]; [P] OV-BROLL; [H] |
| HO4 | **Box size and place.** 15-22% of the frame width, in a corner clear of captions and labels (ours is 21.7%). | Guides say 15-20% of the width. | [P] FACECAM |
| HO5 | **Two host shots in a row change size.** Alternate two framings (1.0 and 1.12) between turns, and in a turn over 4.9 s cut at a sentence boundary to a second clip, 8-15% closer. | The same framing twice reads as a jump cut; he had one angle all 12 times. | [P] AIR; [M] |
| HO6 | **His body agrees with the voice, and never loops in view.** A lean in for a reveal, stillness for grief. No clip plays more than 4 times in a video, full frame and box together, and none returns within 60 s (deal clips like a shuffled deck, one deck for the whole video, over the seconds he is seen). Clips join with a short cross-fade and a slightly varied speed, so he does not snap back to one rest pose every 5 s. A full-frame turn ends before its clip does. | With a mask there are no lips to sell the speech; his movement is all there is. Ours looped 7 clips about 17 times each. | [M]; [H] |
| HO7 | **Never hide the point behind him:** not over the most important real image of a chapter, not over a victim's photo, not over the label zone. | Same reason as HO3. | [H] |
| HO8 | **Absent on purpose:** the first 6 s (the cold open is the story's strongest true picture), reveal holds, documents and maps, the end bed. | "Let them see your great content first"; the first seconds decide who stays. | [O] via BIBLE H1; [M] |
| HO9 | **He stays masked and disclosed.** No lip-sync is faked; the description says the presenter and voice are AI. | A mouth that does not match the sound is a named AI tell; honesty rule HN1. | [P] OPUS-SLOP; [O] YT-AI |

## 9. On-screen text (TX)

Captions say what is spoken. Everything else on screen adds one fact the picture lacks.

| ID | Rule | Why | Source |
|---|---|---|---|
| TX1 | **Text only for a name, a place, a date, a key number or a quoted line.** One extra element at a time, 8 words and 2 lines at most. | Documentary lower thirds are deliberately sparse. A second text layer that repeats the caption is clutter. | [P] LT-DOC, OV-TEXT |
| TX2 | **Hold long enough to read twice:** stable time = max(1.5 s, 0.6 s a word) + 0.5 s, 7 s at most, not counting the animation. 2 words 2.0 s, 5 words 3.5 s, 8 words 5.3 s. Over 12 words: a full card. | Graphics need more time than subtitles because the viewer is not expecting them: "long enough for the viewer to read every word twice". | [E] FRAME; [P] OV-TEXT; [H] formula |
| TX3 | **A stamp appears on the word that says it.** In-time = the first frame of the first spoken word of the date, place or name, tolerance -0.1 to +0.3 s. Never before the previous sentence has ended. It leaves when the idea changes, and never before its fact has been said. | Ours: 9 of 15 labels came 3-10 s early, 5 had gone before the fact was spoken, and 2 contradicted the caption under them ("Vizhai, 26 January 1959" over "On 25 January they reached Ivdel"). The code opens the label with its segment, whichever sentence says it. | [P] OV-TEXT; [M] |
| TX4 | **Same words as the voice, one format a video, no repeats.** The stamp uses the narration's own wording and number format. Fear format: `PLACE · DATE` in capitals. The same text is not shown twice. | Titles and narration should be identical; ours mixed two formats and showed two texts twice. Viewers read mismatched dates as carelessness. | [E] VM-SOUND; [M]; BIBLE 16 (22 comments on inconsistent facts) |
| TX5 | **Animation does not eat reading time.** In and out 0.2-0.4 s. A typewriter reveal finishes within 1.0 s (45 ms a letter at most, faster for long text), then the text sits still for TX2. | A 32-letter stamp typed at 45 ms a letter takes 1.4 s of its 4.5 s. | [P] OV-TEXT; [M] |
| TX6 | **Placement and contrast.** Stamps sit in the left lower third above the captions, inside title-safe margins, never over the host or a face. Contrast 4.5 to 1 or better. | Legibility on a phone. | [P] OV-TEXT (citing WCAG 2.2); [E] FRAME |
| TX7 | **Key-number callout.** The number alone, large, with one unit word ("-30 C", "9 hikers", "1.5 km"), for 2-4 s, on the spoken number. At most one every 20 s (12 s in finance, science and space). | A number seen and heard together is remembered; too many and none stands out. | [P] OV-TEXT; [H] |
| TX8 | **Name card.** Name, then role and year on a second line, 4-6 s, the first time a person is named; again if they return after 3 minutes. Never on an AI-made face. | Standard lower-third practice; a real name on an invented face is deception. | [E] FRAME; [P] PB-DOC; [O] YT-AI |
| TX9 | **Quote card, with its source.** A real quote of 8-30 words on a dark plate or the speaker's real photo dimmed 40-60%; the words appear by phrase with the voice; a name and year line; held TX2 after the last word. Verbatim and sourced, never invented. The caption is hidden while the card shows the same words. | A quote is evidence. BIBLE gate E1: no invented quotes. Netflix: text that duplicates on-screen text "must be deleted". | BIBLE 14 A7, 15 E1; [O] NFX; [H] |
| TX10 | **Provenance tag.** A small "ILLUSTRATION" (or "RECONSTRUCTION") tag on AI pictures of real events, and "ARCHIVE · year" with the source for 3-4 s on a real picture's first use. | Documentary archival producers advise making AI use clear to audiences by lower thirds or top-of-show language. It also makes the real pictures count for more. | [P] APA (via PBS Standards) |
| TX11 | **Chapter cards and the corner tag.** A card is 1.5-3 s, one design, numbered the same as YouTube's chapter list, over the chapter's first picture as often as over the host. The corner chapter tag shows for the first 6 s of a chapter, not the whole chapter. | Ours: six identical openers, numbers one behind YouTube's (fixed on 21 December), and a tag on screen for 477 of 604 s. | [P] OV-TEXT; [M] |
| TX12 | **Genre cards.** Unsolved: one theory card a theory ("THEORY 2 · SLAB AVALANCHE", then best evidence, biggest problem). Listicle: an item number card. Science and tech: one term card per new term. Finance: "ALLEGED" until a conviction. | They are the genre's own pattern interrupts and they match how `BIBLE.md` section 11 structures each genre. | BIBLE 11; [H] |

## 10. Maps, timelines and documents (MP, DC)

| ID | Rule | Why | Source |
|---|---|---|---|
| MP1 | **A map in the first 90 s whenever the story has a place** (60 s for history and places), and again when two or more places or a route are named in one passage. | "Establish place early." It is also the cheapest cure for wrong terrain: show the real place. | [E] AUD; [P] ASYNC |
| MP2 | **Animate only what the sentence needs.** A locator can be still with one moving marker. Routes, spread and change over time are animated. Camera moves are continuous. | A map that jumps between places is disorienting. | [P] ESRI |
| MP3 | **Timing.** On screen 5-12 s. Zoom from region to site in 1.5-3 s with easing, then hold 3 s or more. A route draws at the speed of its sentence (2-4 s). Each label appears on its spoken name (TX3). Three labels at most. | Read-time for a chart or map is 5-12 s. | [P] OV-PACE; [H] |
| MP4 | **A timeline when three or more dates fall inside a minute** (two in true crime and history): one line, the current date lit on its spoken word, earlier dates dimmed, 4-8 s a step, the same design each time. | "When the narration moves through dates, show the dates." Viewers of this niche praise an on-screen timeline. | [P] ASYNC; BIBLE 16 [M] (9 comments) |
| MP5 | **Real geography only, credited.** Maps come from real map data (public-domain relief, or OpenStreetMap with "© OpenStreetMap contributors" on the map), never from an image model. Distances shown match the script. | BR5. Google Earth imagery needs its attribution visible the whole time it shows. | [P] OSM, GES; [H] |
| MP6 | **The script names the camera move.** Building blocks: highlight a point, a line or an area; zoom, pan; draw a route. | From an analysis of 200 map-animation videos: animators write "zoom in here", "highlight this region" into the script. | [R] MAPS |
| DC1 | **Document sequence, 5-10 s:** the whole page for at least 1 s so it is clearly a real page, a slow move that settles on the heading and then the quoted part, the quoted line set by the editor beside the page in time with the voice, then a hold of TX2. | "A printed page fills the frame... a slow camera move drifts across the columns and settles on the key line." A highlight drawn on the exact line needs OCR, which is not installed, so the pull-quote stands in for it. | [P] PB-VOX; [H] |
| DC2 | **A photo is a scene:** wide, then a move in "to reveal a detail the viewer might have missed". Up to three framings (BR7). | See BR7. | [E] BURNS |
| DC3 | **The page must support the line.** If the voice says "the page named nothing", the part shown says exactly that. If the page contradicts the line, use another picture. A translation appears as an editor-set caption beside the original, never as fake print. | Ours played "the page named nothing" over a page listing the causes of death. | [M]; BR5 |
| DC4 | **Light treatment.** Real scans and photos keep their own tone: grain, a soft shadow and a 1-2 degree tilt; no tint, no vignette, nothing laid over the text. | They must keep reading as real. | [H]; GR5 |
| DC5 | **Credit real sources:** a small archive-and-year line for 3-4 s on first use, and in the description. | Transparency; licences require it. | [P] APA; BIBLE 15 E7 |
| DC6 | **A victim's photo is shown plainly and steadily:** no horror grade, no glitch, no push into the eyes, 3 s or more, and no sound hit within 1 s (FX9). No crime-scene or body photographs at all. | Media codes for victims; "crime scenes or accident photos with little to no context" earn no ads. | [P] OVC; [O] YT-ADS |

## 11. The reveal (RV)

The full device below is for the one or two strongest beats of a video; every other beat gets one or two of its
elements, never the same mix twice (RV8). A recipe repeated six times teaches the viewer that a swell means a scare
is coming. P is the end of the payoff line's last word. This matches the chill-beat
recipe in `BIBLE.md` section 8 (a slow set-up line, "...", the fact in ten words or fewer, a beat, one line of what
it means) and the five-part design already in `longedit.chill_design`.

| ID | Rule | Why | Source |
|---|---|---|---|
| RV1 | **The quiet before it is the device.** Order of the full device: build, quick shots, hold, dip, dry voice, pause, low hit, slow return. | "Drop almost everything for a beat or two." "Silence feels powerful because sound existed." | [P] PIX, OV-SOUND |
| RV2 | **Build, P-12 s to P-2 s:** the same bed swells 4-6 dB and turns darker (low-passed near 3.5 kHz). | Anticipation is built, not announced. Already in the code. | [M] code; [P] PIX |
| RV3 | **Quick shots before the hold:** 3-6 shots of 0.8-1.5 s in the 4-5 s before the payoff line, each a detail of what is about to matter. Once a video at most. Skipped when the reveal concerns a victim or grief. | Speed before stillness makes the stillness land. A burst before a death is cheap. | [P] AIR; [H]; BIBLE 15 E4 |
| RV4 | **One held picture from the payoff line's first word to P + 2.5-4 s** (10 s at most), pushing in slowly (0.5-1.0% a second) toward the thing named. Host box off, no label, captions on. No cut during the line or the pause after it. | The viewer must be left alone with the fact. Ours held a picture but ended the hold in the middle of the next sentence. | [M]; [E] AUD |
| RV5 | **The music dips, it never stops:** from P-1.5 s, 6-9 dB under its bed level (8 to start with), held about 6 s, eased back over 2.5 s. Room tone runs under it, and nothing falls below -46 dBFS through a phone's high-pass (MU6). No extra darkening. | "True digital silence can feel like a mistake." At -16 dB our beds sit at -45 to -47 dBFS on a phone: a dropout. At -8 dB all of them stay at -37 to -39. Low-passing at 1.2 kHz as well was measured on 7 beds: no audible change on 6 (0.6 dB or less), and 4 dB lost on `eerie-1`, which would drop it under the floor once ducked. | [P] PIX, IZO; [M] |
| RV6 | **The payoff line is close and dry, then silence:** +1.5 dB at 3 kHz, 1.5 dB lower, then a pause of 1.1-1.8 s (1.7-2.6 s for the strongest beat, 0.4-0.8 s for a micro beat), different each time. | Listeners remember words after a silent pause slightly better; the contrast only works if ordinary lines do not have the boost. | [R] via BIBLE 8; [M] code |
| RV7 | **A low hit after the line, never a jump scare.** A boom 0.1-0.6 s after P on two reveals a video at most, the strongest first; a low tone instead for some. Attack 40 ms or more; no event raises short-term loudness more than 6 LU over the previous 3 s. | Loud one-shots hurt on headphones, and the best horror narrators are praised for working without jump scares. A hit at the same 0.15 s each time is a tick. | [P] HALLOWEEN, WMOJO; [H] limits |
| RV8 | **Ration and vary it.** At most 2 full devices per 10 minutes (1 in true crime), 90 s apart, none in the last 20 s. Every other chill beat gets one or two of: the pause alone, the hold alone, the music thinning, a cut to the real document, or plain delivery. No mix twice in a video. At least one strong fact a video gets no treatment at all. | "If everything is loud, nothing is scary." By the third identical build the audience hears the swell and knows a line is coming. | [P] PIX, OV-SOUND; [M] code (`CHILL_MIN_GAP` alone allows six in 10 minutes); [H] counts |
| RV9 | **The small reveal ("...").** The picture holds through the pause, the bed eases down 2-3 dB, and the 6-words-or-fewer reveal lands on the same picture or on a picture that arrives in the pause. | CT10. It is the everyday version of RV1 and costs nothing. | BIBLE 8; [H] |

## 12. Pattern interrupts (PI)

`BIBLE.md` section 5 plans a content turn every 30-60 s of narration and leaves the visual changes to the editor.
These are the visual ones.

| ID | Rule | Why | Source |
|---|---|---|---|
| PI1 | **A change of format, not just a new picture, every 45-90 s:** at least 7 in 10 minutes, from at least 4 types. Types: map, document, quote card, timeline, host full frame, a run of real photos, a burst, a key-number callout, a theory card, one beat of black. | Ours had one format for ten minutes. Guides suggest a reset every 1-2 minutes and warn against constant motion. | [P] AIR; [M]; [H] interval |
| PI2 | **The first one at 25-35 s.** | That is where the intro retention figure is read (the share still watching at 30 s). | [O] YT-RET; [P] AIR |
| PI3 | **Never the same type twice running, and it lands on a script turn** when one lies within 10 s. | A visual change with no change in the story is decoration. | BIBLE 5 P2; [H] |
| PI4 | **Contrast, not noise.** Heavy treatment only at chapter changes, reveals and emotional peaks; plain cuts between. | "Over-edited videos - endless zooms, whooshes, stacked jump cuts - tire viewers faster." | [P] AIR |
| PI5 | **One beat of black:** 0.3-1.0 s of black with the bed or room tone carrying across, twice a video at most, for a major jump in time. | A second or two of black is usually enough; over 1.5 s reads as the end. | [E] VM-TRANS; [H] |
| PI6 | **Read the retention graph.** Each dip is mapped back to the shot list; a dip on a long hold or a wrong picture is an edit fault to fix in the rules. | YouTube marks dips as where "viewers are abandoning or skipping". | [O] YT-RET |
| PI7 | **One budget for all treatments (fear, per 10 minutes).** Heavy treatments (burst, full reveal, zoom punch, dissolve, beat of black, full card, number callout): 14 in total, 2 in any 30 s. On-screen text events other than captions and AI tags: 18, at least 8 s apart (a chapter card and its corner tag count as one). Sound accents: 12. At least 3 plain stretches of 40-60 s with only straight cuts, pictures, captions, bed and voice. In the first 30 s at most 3 of: stamp, name card, host turn, callout, burst. Over budget, drop in this order: punch, callout, burst, dissolve. | Each device had its own cap and nothing limited the sum: 10 punches, 8 dissolves, 30 callouts, 6 reveals and 20 accents were all allowed in one 10-minute video. The single caps still hold; this one comes first. | [P] AIR; [H] numbers |

## 13. Transitions (TR)

| ID | Rule | Why | Source |
|---|---|---|---|
| TR1 | **At least 95% straight cuts.** | "Ninety-five plus percent of the transitions you'll see... will be simple cuts." | [E] VM-TRANS |
| TR2 | **A dissolve means time or place has changed** (the script's time jump, a memory). 12-20 frames; 24-48 for a memory or grief. At most 4 in 10 minutes in fear, 8 elsewhere. | That is the meaning viewers have learned for it. Ours had none, so "Let's go back five weeks" looked like any other cut. | [E] VM-TRANS; [P] ADOBE-DIS; [H] count |
| TR3 | **Fade to black only at the very end** (after the end bed) or with PI5. | Black in the middle reads as an ending. | [E] VM-TRANS |
| TR4 | **Cheap, so banned:** wipes, page curls, spins, zoom-blur, glitch on ordinary cuts, a whoosh on every cut, a different effect each time. | "The problem is not the effects themselves but their overuse." | [E] VM-TRANS; [P] AIR |
| TR5 | **A chapter card is a transition.** Its sound leads it in (CT6) and the chapter's first picture is already moving under it. | Six identical cards over the host were a template. | [M]; [H] |
| TR6 | **First and last frame.** The first frame is the strongest true picture at full brightness, no logo, no fade. The last frame is the end bed, still moving. | The first frame is the preview. Ours stopped on a 12.7 s repeat of a picture shown four seconds earlier. | BIBLE H1; [M] |

## 14. Grade (GR)

| ID | Rule | Why | Source |
|---|---|---|---|
| GR1 | **One look a video, built in order:** match exposure, neutralise each stock clip's baked-in look, apply the shared look, then one grain layer over everything, host included. | Mixed sources only look like one film after the last two steps. | [P] SOUNDSTRIPE, FRAME-FILM |
| GR2 | **Dark, but always with definition.** Lean on mid-tone contrast, lift the shadows a little, never rely on near-black detail. | Platforms re-encode; shadows band or crush. "It's always going to feel dark... but we're always going to have definition." | [P] IMAGEN, SLASH |
| GR3 | **Luma floor for every shot, stock included,** measured after the grade: mean luma 35 or more of 255; a deliberate night shot may go to 28 if its brightest 5% reaches 110 (a moon, a window, snow); nothing under 22. | Ours: a stock clip at 7.3 of 255 for 6 s, another at 19; stills had a floor, stock had none. | [M]; [H] numbers |
| GR4 | **Neighbours match.** Mean luma differs by 40 at most across a cut unless the cut is a shock; a stock clip's saturation stays within 15% of the video's median. | Shot-to-shot jumps read as amateur; over-saturated palettes are an AI tell. | [P] IMAGEN, OPUS-SLOP; [H] |
| GR5 | **Real photos and documents are exempt from the tint:** grain and a mild contrast match only. | They must keep reading as real; victims get no horror grade. | [M] code (`PLAIN_GRADE`); [P] OVC |
| GR6 | **Encode so shadows survive:** H.264, BT.709, limited range, well above YouTube's 8 Mbit/s suggestion for 1080p (ours is 16). | YouTube converts full range to limited; dark grain needs the bits. | [O] YT-ENC |
| GR7 | **Looks by genre.** Fear: cool, desaturated (saturation 0.72), light vignette, grain. History: warm archive. Finance, tech: clean neutral. Places: natural. Explainer: a little punch. | One look is part of the channel's identity; the genre sets which. | [M] code; [H] |

## 15. Captions (CP)

| ID | Rule | Why | Source |
|---|---|---|---|
| CP1 | **Long videos keep burned-in subtitles for now, to the subtitle standards below. Decision to test:** practitioner advice for long documentaries favours a clean picture plus an uploaded caption track, with burned-in text only for emphasis. `captions.mode` allows `burned`, `cc_only` and `emphasis_only`, so the learning loop can A/B it. | No audience study settles it. Burned-in captions cannot be turned off or translated; many viewers watch muted. | [P] OV-CAP, RIVERSIDE, 3PLAY (consensus, not research) |
| CP2 | **42 characters a line, 20 characters a second at most.** | Netflix's adult limits. In an eye-tracking study most viewers kept up with 20 cps and followed the picture; slow subtitles caused re-reading. | [O] NFX; [R] SZAR |
| CP3 | **Timing.** A cue starts within 2 frames of its first word, lasts 0.83 s at least and 7 s at most, stays 0.5 s after the last word when nothing follows, with a 2-frame gap. Anything shorter is merged into its neighbour. No one-word cue. | Ours had 22 cues under 0.6 s and 21 one-word leftovers ("place.", "inquest."). | [O] NFX (timing guide; the 7 s figure from a search summary); [M] |
| CP4 | **Captions respect cuts.** A cue that would end within 0.5 s before a cut is extended to the cut less 2 frames; one that starts within 0.5 s after a cut starts on it. | A cue that flashes across a cut for a few frames is a flicker. | [O] NFX |
| CP5 | **Break by sense, not by count.** Break after punctuation or before a conjunction or preposition; never end a cue on "the", "of", "and". | Ours: "Their food and belongings were still in" / "place." | [O] NFX; [M] |
| CP6 | **A caption never doubles a card.** While a quote card or full-screen number shows the same words, the caption for that phrase is hidden. A short stamp may coincide with its caption. | Redundant on-screen text "must be deleted". A stamp is a different kind of information. | [O] NFX; [H] exception |
| CP7 | **Emphasis, sparingly.** At most one accent-coloured word in a cue and in at most 15% of cues (25% for explainers): a number, or a name on first mention. | Ours had no emphasis at all, which reads as raw subtitles; colour on every line reads as a Short. | [M]; [H] |
| CP8 | **Never burn in and upload the same SRT.** | Viewers with captions on see the text twice. | [M] FIX-PLAN m4 |

## 16. The end screen (EN)

| ID | Rule | Why | Source |
|---|---|---|---|
| EN1 | **Platform facts.** End screens sit in the last 5-20 s; the video must be 25 s or longer; up to 4 elements on 16:9. | YouTube says to plan for the last 20 s while editing. | [O] YT-END |
| EN2 | **The last 12-20 s (15 s by default) are an end bed, not a frozen picture** (the whole time after the last word is about 19 s: half a second, the final picture for 4 s, then the bed): a slow moving background that is not a repeat of a recent shot, the host on the left third or absent, and the right two thirds free for 2 elements (next video, subscribe). | Ours froze a picture already shown four seconds earlier for 12.7 s. | [O] YT-END; [M]; [H] layout |
| EN3 | **The voice runs over the first 5-8 s of the bed** with one line of 12 words or fewer that points to the next video. No "thanks for watching". | Keep the outro "to a single line or cut it". BIBLE R3: once the payoff lands, close fast; R4: leave room. | [P] AIR; BIBLE 9 |
| EN4 | **The final story picture is held 3-6 s,** and it is the plan's `ending.last_image`: the hook's detail, now understood. | Peak-end rule; the ending calls back to the hook. | BIBLE 9 R1, R2 |
| EN5 | **The music carries to the end and fades over the last 4 s.** No fade to black before the end screen ends. | A black end screen hides the elements. | [O] YT-END; [H] |

---

## 17. Sound: the voice chain (VO)

A synthetic voice has the opposite problem to a home recording. It is already noise-free, level and dry. It needs a
little of what a real booth leaves in, not more polish. Prosody comes first: varied pauses and unhurried reveals do
more than any filter.

| ID | Rule | Why | Source |
|---|---|---|---|
| VO1 | **Order:** high-pass, mud cut only if boomy, light compression, de-ess, presence, room, then the mix limiter. | Standard vocal chain order. | [P] RYS |
| VO2 | **High-pass at 70 Hz, no higher.** | Guides say 80-100 Hz, but this voice sits near 96 Hz; 100 Hz would thin the depth the owner wants. | [P] RYS; [M] |
| VO3 | **Compress lightly:** 2.5 to 1, 2-4 dB of reduction, attack 15 ms, release 120 ms, soft knee. | Heavy compression makes a voice "lifeless and unnatural", and this voice is even already. | [P] RODE, RYS |
| VO4 | **De-ess around 4-8 kHz only as needed; presence of +1.5 dB near 3.5 kHz on ordinary lines only if dull.** | Intelligibility lives at 1-4 kHz. Payoff lines have their own boost (RV6), which only works by contrast. | [P] RODE, SOS |
| VO5 | **A small, constant room:** early reflections under 30 ms at -20 dB or lower, no tail, the same on every line. | A voice with no space at all is part of the "too clean" feel. | [P] IZO-VOC ("less is more"); [H] |
| VO6 | **Room tone under the whole track,** about -58 dBFS, 120 Hz to 6 kHz. | Lines are synthesised one call at a time; when room tone goes missing "the brain notices". The narration spec allows a noise floor up to -60 dB and requires room tone at head and tail. Our room tone is all below 250 Hz, which a phone cannot play. | [P] IZO; [O] ACX; [M] |
| VO7 | **A few quiet breaths:** before about one sentence in four, only after a pause of 0.8 s or more, about -30 dB, 0.25-0.35 s. | Listeners judging whether a voice is synthetic use breathing and rhythm. A breath before every sentence is its own tell. | [R] DEEPFAKE (search summary); VOICE-FINDINGS |
| VO8 | **Payoff lines are close and dry** (RV6); nothing else is. | Contrast. | [M] code |
| VO9 | **Line-to-line level within 3 LU,** voice stem at -14.5 LUFS before the mix. | No line should jump out. | [O] ACX (stem spec); [H] |
| VO10 | **Pauses are varied, by meaning.** Inside a thought 0.25-0.45 s; a fast follow of 0.18-0.30 s before a sentence of 5 words or fewer or one starting And, But, So; sentence end 0.45-0.75 s; segment end 0.7-1.0 s; before a "..." reveal 0.7-1.2 s; after a payoff 1.1-1.8 s (strongest 1.7-2.6 s). A payoff line, the last line of a reveal and a tension passage never get the fast follow. Jitter 15%. No three values may cover more than 60% of the pauses. Speed 0.88-0.90. | Ours: three exact values made up 91% of pauses and none was under 0.5 s, so no sentence ever followed another quickly. Even pauses are called the most fixable AI tell. | [M]; [P] OPUS-SLOP; VOICE-FINDINGS; BIBLE 8 |

The chain as one ffmpeg filter. Run on our real voice it lowered the level by 3-6 LU and added 29 ms (the tail of the
room), so the code must trim it to the input's length and measure the loudness after it (`EDIT_HOOKS.md` H12). The
values are not tuned by ear and must be auditioned first:

```
highpass=f=70:poles=2,equalizer=f=300:t=q:w=1.2:g=-2,
acompressor=threshold=-20dB:ratio=2.5:attack=15:release=120:knee=6,
deesser=i=0.4:m=0.5:f=0.5,equalizer=f=3500:t=q:w=1:g=1.5,
aecho=1.0:1.0:11|19|29:0.10|0.07|0.04
```

## 18. Sound: music (MU)

Owner rules, kept: music from the first second to the last, the mood follows the sections, dips and never cuts,
never over or interrupting the voice.

| ID | Rule | Why | Source |
|---|---|---|---|
| MU1 | **Voice first.** Set the narration, then place everything under it. Judge the mix by whether the words are effortless. | Standard practice. | [P] OV-SOUND |
| MU2 | **Music 12-14 LU under the voice while it speaks, never under 10,** measured as heard (speech-gated loudness of the voice minus the bed's over the same spans). | In listening tests on documentary mixes, professional mixers chose 9 +/- 3 LU; non-experts wanted about 4 LU more; the authors recommend 10 LU or more. Ours sits 18.6 dB under, so the music is barely there. | [R] TORC; [M] |
| MU3 | **Duck slowly and shallowly; if you can hear it move it is wrong.** 4 dB of duck on a bed already 9 LU down, easing down over 0.3 s and back over 1.0 s. | A strong duck makes "obvious peaks and troughs". The code's 10 dB duck plus the 9 LU gap is the 19 dB we measured. | [P] BORIS, OV-SOUND; [M] |
| MU4 | **Let it breathe in the gaps.** In a pause of 1.5 s or more the bed comes back up and eases down before the next word. In ordinary pauses it sits near -31 to -26 dBFS. | Ours never came up: any pause under 1.6 s kept the duck on, and 121 of 128 pauses were shorter. | [P] OV-SOUND; [M] |
| MU5 | **Carve, do not only turn down:** a cut of 2.5 dB at 2.5 kHz in the bed. | Consonants live at 1.5-4 kHz; a dark bed can sit closer to the voice. Already in the code. | [P] SOS, RODE; [M] code |
| MU6 | **A phone must hear it.** At least 35% of a bed's energy lies between 200 and 1,500 Hz; the bed loses 8 dB at most through a 200 Hz high-pass; and no pause anywhere falls below -46 dBFS through that high-pass. | Phone speakers give little below 200 Hz. Ours: 88% of the bed's energy below 300 Hz, and the after-beat pauses at -45 to -47 dBFS. | [P] LANDR, SOS; [M]; [H] numbers |
| MU7 | **The mood changes with the section, by cross-fade.** A new cue at a chapter or emotional turn, cross-faded over 3-6 s at a sentence break. | Looping one track goes static. Already in the code. | [P] AIR; [M] code |
| MU8 | **Dips are never silence** (RV5). Contrast comes from thinning the layers and from the dry voice as well as from level. | Stable volume is on by default and "balances the range between quiet and loud", so a pure level change is partly undone. | [O] YT-VOL |
| MU9 | **Start and end.** The music is there within 0.3 s of the first frame; it runs under the end bed and fades over the last 4 s. | A slow fade-in made the first seconds sound empty. | [M] code; EN5 |
| MU10 | **A different bed set every video:** a new seed for each made bed, and never the same set on consecutive uploads. | DD5. The app pre-makes three variants per mood, too few for a regular channel. | [O] YT-SPAM; [M] |

## 19. Sound: effects (FX)

| ID | Rule | Why | Source |
|---|---|---|---|
| FX1 | **Vocabulary by genre.** Fear: room tone, the picture's own ambience, the chapter swell, a low boom, a low cluster tone, one heartbeat a video, radio static when a recording is in the story, a soft paper sound on a document. Banned in fear: whoosh, pop, ding, impact stingers, risers that land on a word, jump scares, meme sounds. Explainers add: riser and hit into a chapter, a whoosh on a card or format change, a pop on a number callout, a ding on a list item. | "Quiet does the work." The explainer set reads as playful in a fear story. | [M] code; [P] PIX, OV-SOUND |
| FX2 | **Never on a word.** Every effect sits in a pause, 0.08 s clear of the words on both sides; one that does not fit is moved up to 1.5 s or dropped. | Owner's rule. Already in the code (`fit_to_pauses`). | Owner; [M] code |
| FX3 | **Caps.** Accents (everything except room tone and ambience): 12 in 10 minutes in fear (10 in ghost stories), 4 a minute in explainers, 5 in listicles, never two within 4 s, never the same sample within 60 s (vary the seed or pitch by 3%). | No source gives a number. Named mistakes: sound on every cut, the same effect repeated, effects added because the video feels boring. Ours used one swell six times. | [P] OV-SOUND; [M]; [H] |
| FX4 | **No whoosh on ordinary cuts.** A whoosh marks real motion: a chapter card, a map move (and never in fear). | "Do not force sound onto every transition." | [P] OV-SOUND |
| FX5 | **Pictures have sound.** Under a picture of wind, fire, rain, a train, a forest at night, a room or a crowd, lay that ambience 15-20 LU under the voice, leading its picture by 6-12 frames and tailing 6-15 (CT6). | Under an archive photo an editor adds faint matching ambience so it "doesn't feel dead". Ours: a blizzard with no wind, a camp fire with no fire. The listening study recommends 15 LU or more for commentary over ambience. | [E] AUD; [R] TORC; [M] |
| FX6 | **A swell ends before the word.** A build stops 80-150 ms before the first word it leads to; one swell or riser a chapter at most, plus the card's. The card's swell is its own short sound (0.6 s) that fits the pause before a card, instead of a longer one cut down. | Sources differ on whether a riser lands on the hit; under narration it must not cover a consonant. Ours cut all six 2 s swells to about 1 s. | [P] PIX, EPI-SUS; [M] |
| FX7 | **No jump scares.** No event raises short-term loudness more than 6 LU over the previous 3 s; momentary loudness stays within 5 LU of the integrated level; every hit has an attack of 40 ms or more. | Most listening is on headphones or earbuds. | [P] HALLOWEEN, SOS; [H] limits |
| FX8 | **Low sounds carry harmonics a phone can play:** the audible part of a drone, boom or tone sits at 150-400 Hz, below the speech band. | A 30-80 Hz drone works on good speakers only: "add a little higher harmonic content so it still comes through". | [P] PIX, LANDR |
| FX9 | **Nothing hits under a victim's name or photo.** The bed may dip; no boom, sting, swell or heartbeat within 1 s. | Respect for victims; BIBLE R6. | [P] OVC; BIBLE 9 |
| FX10 | **The remove-half test.** Mute half the decorative effects and keep the version that sounds cleaner; every name and number must be clear at low volume. | A qualitative test where no number exists. | [P] OV-SOUND |

## 20. Sound: mastering (MA)

| ID | Rule | Why | Source |
|---|---|---|---|
| MA1 | **-14 LUFS integrated: correct once when the mix is more than 0.5 LU off, accept -15 to -13,** measured on the final mix. | YouTube's reference is about -14; louder uploads are turned down and quieter ones are not turned up. (YouTube does not publish the method; -14 is the engineering consensus.) Ours: -14.6 after one correction already. A third full mix for the last half LU costs 30-50 s and nobody hears it. | [P] PA; [M] |
| MA2 | **True peak -1 dBTP or lower,** with a 4x oversampled limiter at -1.5 dBFS. | Lossy encoding raises inter-sample peaks. Ours: -1.4. | [P] PA; [M] code |
| MA3 | **The limiter works 2 dB at most.** More means the mix is wrong upstream. | Standard practice. | [P] RYS |
| MA4 | **Loudness range 4-7 LU, and 2-5 LU between the quietest and loudest 30 s.** Build contrast by removing layers and changing tone, not only by level. | Ours was level within 1.7 LU for ten minutes. Stable volume flattens pure level changes. | [O] YT-VOL; [M]; [H] |
| MA5 | **AAC-LC, 48 kHz, stereo, 384 kbit/s.** | YouTube's recommended upload audio. Ours is 192. | [O] YT-ENC |
| MA6 | **Check on a phone speaker, earbuds and in mono** before a sound rule is called satisfied; keep everything under 100 Hz in the centre. | Phone speakers are mono in practice and low end spread in stereo cancels. | [P] SOS, LANDR |
| MA7 | **No digital silence over 0.5 s anywhere.** | Viewers hear a dropout, not a pause. Already checked in the code. | [P] PIX, IZO; [M] code |

---

## 21. Script and edit agree (SC)

`BIBLE.md` and `ARCHITECTURE.md` give the writer devices. Each one has an edit treatment, so the edit never works
against the script. The plan's `retention` object and the segment beats carry what the edit needs.

| ID | The script does this | The edit does this | Source |
|---|---|---|---|
| SC1 | Line 1 holds the core tension (BIBLE H1) | The strongest true picture, 4 s at most, no host, no card, no text until something is said | SL3, HO8 |
| SC2 | Title and thumbnail promise paid in 15-30 s (H3, `promise_words`) | The promised object on screen, as itself, by 30 s | BR10 |
| SC3 | Date and place by sentence 2, never as first words (H9) | A stamp on those spoken words | TX3 |
| SC4 | Plant and payoff: "Remember the boots?" (L8, `retention.plants`) | When planted: hold on the detail with a push toward it. When paid: the same picture again, once, exempt from DD1 | MV5, DD1 |
| SC5 | Talk to the viewer in the first 30 s (H5) | The host's first full-frame turn, 3-6 s | HO1 |
| SC6 | A spoken time jump: "Let's go back five weeks." | A dissolve, a date stamp, a map or timeline beat; a music cue change is allowed here | TR2, MP4, MU7 |
| SC7 | Re-hook at each chapter start, by device (`retention.rehooks`) | `question`: host full frame. `callback`: the planted picture. `stakes`: a real photo of the person, plain grade, no effect. `evidence`: the document or photo itself. `time_jump`: as SC6 | HO1, DC1, DC6 |
| SC8 | Signposts ("now here's the thing", "hold on to that") | Host full frame or a punch on the box, 3-5 s | HO1, MV10 |
| SC9 | A rhetorical question | No cut for 0.4 s after it; the host if it addresses the viewer | CT10 |
| SC10 | "..." before a reveal of 6 words or fewer; chill beats | The small reveal (RV9); the full reveal (RV1-RV8) | section 11 |
| SC11 | Certainty said aloud: record, reported, theory, unknown (S13); theories each with best evidence and biggest problem | Record: the document or an ARCHIVE tag. Reported: "AS REPORTED". Theory: a theory card. Unknown: no picture that claims an answer | TX10, TX12 |
| SC12 | One mid-video ask after the first big payoff (`cta_after`); endings R1-R7 | The ask: host full frame, no graphics, no sound. The ending: `ending.last_image`, then the end bed; no hit under a victim's name | HO1, EN2-EN4, FX9 |

One request to the writer's owners (not required for the rest to work): the end bed needs one spoken line of 12 words
or fewer that points to the next video (EN3). Today the plan has no field for it.

## 22. Shorts (SH)

All vendor guidance and house values. A Short has no room for a wrong picture.

| ID | Rule | Why | Source |
|---|---|---|---|
| SH1 | **A visual change every 2-4 s.** Median shot 1.8-3.0 s (2.0-3.0 in fear), no shot over 5 s, movement in every shot. A line over 3.5 s gets a second picture or a clearly different framing at a word gap. | Guides range from 1 to 5 s; for a story Short "a new visual or story beat every 5-7 seconds" at the least. The code shows one scene per line. | [P] OPUS-LEN; [M] code; [H] |
| SH2 | **First frame and first cut.** The first frame is the Short's strongest picture, never black, blurry or a logo, with a 3-6 word hook on it within 0.3 s. The first cut comes within 2 s. | The first frame is the feed preview. | [P] YTSHARK; BIBLE 12 |
| SH3 | **Length follows the story:** quick fact 15-30 s, story 30-45 s, longer only if exceptional. | Market data in BIBLE 12: under 30 s gets the most views a day in fear. | [P] OPUS-LEN; BIBLE 12 [M] |
| SH4 | **Stills move faster than in long videos:** 2-3% a second (0.7-1.0% for a picture with people), 12% in all at most, toward the named thing. | A 3% push over a whole scene is under 1% a second on a 3-4 s scene: nearly still on a phone. | [M] code (`STILL_PUSH`); [H] |
| SH5 | **One zoom punch or format change every 3-6 s** (every 6-12 s in fear), the hardest on the reveal. | Normal for the format; in fear fewer, so the reveal's one lands. | [H] |
| SH6 | **Captions: burned in, 1-3 words a beat, the active word highlighted, in time with the voice (0 to 0.1 s early).** Fear uses white plus one accent colour, not the five-colour palette. | In 13.5 million clips, 80% had captions and 79% animated ones (how common, not proof of effect). A rotating bright palette reads as playful. | [P] OPUS-CAP; [M] code |
| SH7 | **Safe area (1080x1920).** Keep text out of the top 288 px, the bottom 480-670 px and the right 110-160 px. | The app's buttons and title cover those bands. No official figure exists; these are a vendor's cautious margins. Our caption style has a 60 px right margin. | [P] REAP; [M] code |
| SH8 | **Sound.** One bed from first frame to last (owner rule). Fear: one swell into the payoff, one low hit after it, the bed dipped under it; no pop, whoosh or ding. Others: an accent every 3 s at most, 12 in all. | Already in the code; kept. | [M] code |
| SH9 | **End on the line that loops back to the first frame.** No outro, no fade, no "follow for more". | BIBLE 12: the last line echoes line 1 so the replay loops. | BIBLE 12; [P] SME |
| SH10 | **The same honesty and exact-noun rules as long videos.** | Sections 6 and 23. | - |

## 23. Real without deceiving anyone (HN)

| ID | Rule | Why | Source |
|---|---|---|---|
| HN1 | **The altered or synthetic content disclosure is Yes on every upload.** | YouTube requires it for realistic scenes that did not occur as shown. "Disclosing AI content alone won't limit a video's audience or impact its eligibility to earn money." Not disclosing can bring labels, removal or suspension from the Partner Programme. | [O] YT-AI |
| HN2 | **AI pictures are illustrations, and look like it:** tagged (TX10), named in the description, treated visibly differently from real scans (GR5). | Generated material presented as real "can be passed along" and distort the record. | [P] APA |
| HN3 | **No real name on an AI face; no AI-made evidence or text** (BR5, BR6, TX8). | Same. | [O] YT-AI; [P] OV-BROLL |
| HN4 | **Victims:** real photos only from published, licensed sources, shown plainly (DC6); no body or crime-scene photographs; no AI voice, first-person narration or animated photo of a dead or abused person. | YouTube prohibits content that "realistically simulates deceased or abused individuals describing their death"; disclosure "is not a free pass". | [O] YT-HAR, YT-ADS; [P] OVC |
| HN5 | **Techniques are learned; nothing is copied.** No creator's footage, script, voice, name, face, thumbnail style or channel look. No YouTube video or transcript is downloaded. | Owner's rule and the reused-content policy. | Owner; [O] YT-MON |
| HN6 | **Each video differs in substance, sound and look** (DD5, MU10), with credits in the description and corrections made openly. | The monetisation policy excludes templated, mass-produced videos; the same intro and outro are fine when the bulk differs. | [O] YT-MON, YT-SPAM |

## 24. Genre switches

Every genre uses sections 2-23. A genre changes only what is in this table; `edit_style.json` holds the numbers.
The parent (`fear` or `explainer`) comes from `genres.json`.

| Genre key | Pace | Pictures and text | Sound | Reason |
|---|---|---|---|---|
| `true_crime` (fear) | Fear default | Timeline when 2 dates fall in a minute; documents; map; ARCHIVE tag on every real picture; victims plain (DC6) | Case-file beds; 1 full reveal device per 10 minutes; no hit near a victim | Evidence-led; viewers praise real evidence and timelines (BIBLE 16) |
| `unsolved_mystery` (fear, default) | Fear default | Map in the first 90 s; one theory card a theory; the hook's detail is the last picture | Cold and case-file beds | BIBLE 11.2 structure |
| `ghost_legend` (fear) | Slower: median 4.2-5.5 s, dread 6-9 cuts a minute, a quarter of the runtime may sit in long holds, fewer bursts | "AS REPORTED" on witness claims, "RECONSTRUCTION" on AI scenes; nothing shown as proof; runs of real photos of the place | Ambience carries the place; 10 accents in 10 minutes; a low tone, not a boom | Reticence over blatancy (BIBLE 11.3) |
| `creepy_history` (fear) | Fear default | Half the screen time real; photos as scenes; maps and dates | Fear default | Archive is the point |
| `history` | 4-6 s body, action 2-4 s; median 3.8-5.0 s | Map in 60 s; timeline at 2 dates; half the screen time real; warm archive look; no AI shown as archival | Explainer set, restrained | History viewers fact-check (BIBLE 11.5) |
| `listicle` | Quicker: median 3.0-4.0 s; format change every 30-60 s | A number card opens each item; the count stays visible | Up to 5 accents a minute; a whoosh on item cards | Items are the structure |
| `science` | Median 3.5-5.0 s; diagrams held up to 12 s while they change | Term labels on the spoken term; number callouts every 12 s at most; the wrong answer shown, then crossed out | Explainer set | Diagrams must be read (BIBLE 11.7) |
| `space` | Slow: median 4.2-6.0 s; real footage held up to 10 s | Scale comparisons with an everyday object; public-domain agency footage first | 2 accents a minute; wide, calm beds | Calm awe (BIBLE 11.8) |
| `biography` | Median 3.8-5.0 s | A life timeline; photos as scenes; dissolves for jumps in time; no invented faces | Explainer set, restrained | BIBLE 11.9 |
| `finance` | Explainer default; charts held up to 12 s while they change | The number is the picture; "ALLEGED" until a conviction; clean neutral look | Explainer set | BIBLE 11.10 |
| `tech` | Quicker: median 3.0-4.2 s | One term card per new term; screens and diagrams long enough to read; no ad look | Explainer set | BIBLE 11.11 |
| `places` | Median 3.8-5.2 s | Map in 60 s; an establishing wide before any detail; then-and-now pairs; natural look | The place's own ambience; 2.5 accents a minute | BIBLE 11.12 |
| `explainer` | Explainer default | Explainer default | Explainer default | - |

## 25. Decisions taken here (the owner wants results, not questions)

1. **Subtitles stay burned in on long videos**, fixed to the standards in section 15, and the SRT is not uploaded
   with them. The clean-picture option is left as a switch for the learning loop to test (CP1).
2. **"Never the same move twice in a row" is strict** (MV4): one in a row, not the two that the research notes
   allowed.
3. **Shots under 2 s: 6-16% in fear,** not the 18% of the mixed-genre reference set (SL1, SL7).
4. **The film-research target "mean at least 1.25 times the median" is not used.** The prototype planner gives 0.97
   on a narrated script, and reaching 1.25 would take many more very short shots than suits a fear story.
5. **A stamp may share the screen with its caption** (CP6); only quote cards and full-screen numbers hide theirs.
6. **Document highlights are off** until an OCR step exists; the pull-quote stands in (DC1).
7. **Parallax (2.5D) is off.** A fake-looking fill behind a cut-out is worse than a plain push, and no source gives
   an amount.
8. **When the budget and a single rule disagree, the budget wins** (PI7), and when real pictures run out the video
   gets shorter or the topic changes (BR11); AI does not fill the gap.
9. **He is on screen less** (HO3): the box follows from how many clips exist, not from a wish.

## 26. What could not be sourced or checked

- No source gives a percent-per-second figure for a move on a still, an effects-per-minute figure, a luma floor,
  attack and release times for ducking music under narration, or a room-tone level for a synthetic voice. All are
  [H].
- No published guidance exists for how often a masked host should appear in a narration-led video. HO2 and HO3 need
  an A/B on retention.
- The speech-against-music study (TORC) was a listening test on TV documentary mixes, not phones in noise; phones
  argue for a larger gap, not a smaller one. The 9 +/- 3 LU mixer figure came from search snippets of the paper.
- The BBC subtitle guidelines were read only through a secondary summary; the Netflix 7 s maximum came from a search
  summary. Several pages behind the vendor guidance could not be opened and were read as search summaries.
- **Nothing in this file has been rendered.** The cut planner was prototyped on the first video's timing only; the
  look-alike threshold was calibrated on that one video (blue-grey snow pictures: another story may need another
  value); the ffmpeg chains were checked to parse and run, not auditioned. The budget (PI7), the asset counts (BR11)
  and the host shares (HO2, HO3) are arithmetic and judgement, not measured on viewers. The sound numbers in MU3, MU4, MU6 and
  RV5 are derived from measurements of one mix and must be listened to on a phone before they are trusted.
- The code constants quoted were read on 2026-12-22 while other jobs were editing the project.

## 27. Sources

Research and standards
- CUT10: Cutting, DeLong, Nothelfer (2010), Attention and the evolution of Hollywood film. https://www.psychologicalscience.org/journals/psychological-science/0956797610361679/
- CUT18: Cutting, DeLong, Brunick (2018), 295 films. https://pmc.ncbi.nlm.nih.gov/articles/PMC5849648
- SMITH: Smith & Henderson (2008), Edit blindness. https://doi.org/10.16910%2Fjemr.2.2.6
- SZAR: Szarkowska & Gerber-Moron (2018), Viewers can keep up with fast subtitles. https://pmc.ncbi.nlm.nih.gov/articles/PMC6007935
- TORC: Torcoli et al. (2019), Preferred levels for background ducking, J. Audio Eng. Soc. 67(12), DOI 10.17743/jaes.2019.0052. https://cris.fau.de/publications/234640600
- MAPS: MapStory (2025), 200 map-animation videos. https://arxiv.org/html/2505.21966v1
- DEEPFAKE: Human perception of audio deepfakes. https://arxiv.org/abs/2512.09221v1 ; https://arxiv.org/abs/2410.03791
- NFX: Netflix English Timed Text Style Guide. https://partnerhelp.netflixstudios.com/hc/en-us/articles/217350977 ; timing guidelines https://partnerhelp.netflixstudios.com/hc/en-us/articles/360051554394-Timed-Text-Style-Guide-Subtitle-Timing-Guidelines
- ACX: audio submission requirements. https://help.acx.com/s/article/acx-audio-submission-requirements

YouTube official
- YT-RET: audience retention key moments. https://support.google.com/youtube/answer/9314415
- YT-END: end screens. https://support.google.com/youtube/answer/6388789
- YT-AI: disclosing altered or synthetic content. https://support.google.com/youtube/answer/14328491
- YT-ENC: recommended upload encoding settings. https://support.google.com/youtube/answer/1722171
- YT-ADS: advertiser-friendly content guidelines. https://support.google.com/youtube/answer/6162278
- YT-SPAM: spam, deceptive practices and scams policies. https://support.google.com/youtube/answer/2801973
- YT-MON: channel monetisation policies. https://support.google.com/youtube/answer/1311392
- YT-VOL: Stable volume. https://support.google.com/youtube/answer/14106294
- YT-HAR: harassment and cyberbullying policies. https://support.google.com/youtube/answer/2802268
- TC-2026: reporting on the 2026 inauthentic-content clarification. https://techcrunch.com/2026/07/20/youtube-clarifies-policies-around-ai-slop-and-upsetting-videos/

Working editors and filmmakers
- AUD: Steve Audette (Frontline), Art of the Cut. https://www.provideocoalition.com/art-of-the-cut-with-steve-audette-of-frontline/
- BURNS: Ken Burns and others on moves over stills (Poynter). https://www.poynter.org/news/meaning-motion-ken-burns-and-his-effect
- HHS: Hayden Hillier-Smith interview. https://news.thepublishpress.com/p/whats-like-edit-logan-paul
- BEAST: MrBeast's change of pace, with cut counts (Tubefilter). https://tubefilter.com/2024/03/04/mrbeast-editing-style-number-of-cuts-per-video/
- MURCH: Walter Murch's Rule of Six (summary). https://www.studiobinder.com/blog/walter-murch-rule-of-six/
- VM-SOUND: Videomaker, Editing Picture to Sound. https://www.videomaker.com/article/7370-edit-suite-editing-picture-to-sound/
- VM-TRANS: Videomaker on transitions. https://www.videomaker.com/article/c3/7188-edit-suite-the-language-of-transitions/ ; https://www.videomaker.com/article/c3/12238-to-page-curl-or-to-cut/ ; https://www.videomaker.com/article/c3/15373-transition-effects/
- VM-JUMP: Videomaker on jump cuts. https://www.videomaker.com/article/p01/18565-dr-strangeedit-or-how-i-learned-to-stop-worrying-and-love-the-jump-cut-0/
- FRAME: Frame.io, lower thirds. https://blog.frame.io/?p=3992 ; FRAME-FILM https://blog.frame.io/2019/10/21/emulating-film-look/
- PB-DOC: PremiumBeat, documentary cutting tips. https://www.premiumbeat.com/blog/12-video-editing-tips-cutting-documentary/ ; PB-VOX https://www.premiumbeat.com/blog/replicating-vox-motion-graphic/
- NFS: No Film School, b-roll tips. https://nofilmschool.com/b-roll-editor-tips
- APA: Archival Producers Alliance guidance (PBS Standards). https://www.pbs.org/standards/blogs/standards-articles/archival-producers-alliance-develops-guidelines-for-ai-use-in-documentaries

Practitioner and vendor guidance
- OV-PACE: https://www.overseeros.com/blog/how-often-should-visuals-change-youtube-video
- OV-BROLL: https://www.overseeros.com/blog/how-to-use-b-roll-in-youtube-videos
- OV-TEXT: https://www.overseeros.com/blog/how-long-should-on-screen-text-stay-youtube
- OV-CAP: https://www.overseeros.com/blog/should-you-add-captions-to-youtube-videos
- OV-SOUND: https://www.overseeros.com/blog/youtube-sound-design
- AIR: AIR Media-Tech, retention editing. https://air.io/en/youtube-hacks/advanced-retention-editing-cutting-patterns-that-keep-viewers-past-minute-8
- 1OF10: A-roll and B-roll. https://1of10.com/blog/a-roll-vs-b-roll/
- OPUS-LEN: https://www.opus.pro/blog/ideal-youtube-shorts-length-format-retention ; OPUS-CAP https://www.opus.pro/blog/youtube-shorts-caption-subtitle-best-practices ; OPUS-SLOP https://www.opus.pro/blog/ai-slop-aesthetic-12-tells ; OPUS-BROLL https://www.opus.pro/blog/does-b-roll-increase-watch-time
- REAP: short-form safe zones. https://reap.video/blog/short-form-video-safe-zones
- YTSHARK: https://ytshark.com/how-to-edit-youtube-shorts/
- SME: Social Media Examiner on Shorts retention (via BIBLE.md).
- ASYNC: faceless true crime channel. https://async.com/blog/faceless-true-crime-youtube-channel
- REENACT: re-enactment conventions. https://commonplace.online/article/shooting-back/
- OVC: US Office for Victims of Crime media code. https://ovc.ojp.gov/sites/ovc/files/pubs/OVC_Archives/reports/crt/appendf.htm ; Newcastle University true-crime code https://from.ncl.ac.uk/true-crime-ethics-code-of-conduct
- LT-DOC: a documentarian's guide to lower thirds. https://soundstripe.com/blogs/a-documentarians-guide-to-lower-thirds
- CAPCUT: J and L cuts. https://www.capcut.com/create/j-cuts-and-l-cuts-dialogue-edits ; EPI-JL https://www.epidemicsound.com/blog/j-cuts-and-l-cuts/
- VIDIO: Ken Burns effect. https://www.vidio.ai/blog/article/what-is-ken-burns-effect ; KB-IMOVIE https://oreilly.com/library/view/imovie-6/0596527268/ch09s03.html ; ADOBE-KB https://community.adobe.com/questions-529/animate-old-photos-28461
- TELLA: punch-ins. https://www.tella.com/docs/help/tips/punch-in-zoom-in-on-your-camera.md
- ADOBE-DIS: dissolves. https://www.adobe.com/creativecloud/video/post-production/transitions/dissolve
- ESRI: animated maps. https://www.esri.com/arcgis-blog/products/arcgis-storymaps/mapping/getting-the-most-from-animated-maps
- OSM: attribution. https://osmfoundation.org/wiki/Attribution ; GES https://earth.google.com/studio/docs/attribution/
- FACECAM: https://clip.dor.gg/en/blog/record-game-with-facecam
- RIVERSIDE: https://riverside.com/blog/closed-captions-vs-open-captions ; 3PLAY https://www.3playmedia.com/blog/open-captioning-use/
- SOUNDSTRIPE: matching stock. https://soundstripe.com/blogs/make-stock-video-match-shot-video
- IMAGEN: grading mistakes for small screens. https://imagen-ai.com/valuable-tips/common-video-color-grading-mistakes-for-social-clips/ ; SLASH https://www.slashfilm.com/1174368/how-the-last-of-us-cinematographer-avoided-hbos-too-dark-curse-exclusive
- PIX: horror sound design. https://pixflow.net/blog/horror-sound-design/ ; EPI-SUS https://epidemicsound.com/filmmaking/suspense-sound-effects
- HALLOWEEN: effects against music. https://jackrighteous.com/en-us/blogs/guides-using-suno-ai-music-creation/halloween-sound-effects-vs-background-music-creators-2026 ; WMOJO https://watchmojo.com/articles/top-10-best-youtube-horror-storytellers
- SOS: Sound On Sound, Mixing for mobile. https://www.soundonsound.com/techniques/mixing-mobile ; LANDR https://blog.landr.com/make-bass-audible-phone-speakers
- RODE: audio processing for podcasting. https://rode.com/en/about/news-info/a-guide-to-audio-processing-and-fx-for-podcasting ; RYS https://rysupaudio.com/blogs/news/best-vocal-chain-order ; IZO-VOC https://www.izotope.com/en/learn/crafting-a-basic-vocal-chain.html
- IZO: room tone. https://www.izotope.com/en/learn/basics-of-room-tone-audio-editing
- BORIS: audio ducking. https://borisfx.com/blog/what-is-audio-ducking-and-how-is-it-used/
- PA: Production Advice, How loud. https://productionadvice.co.uk/how-loud/

Our own
- [M] `scratchpad/youtuber/edit/ours.md`, `ours_numbers.json` (the first video measured); `craft.md`,
  `niche_sound.md` (the research these rules were distilled from); `proto/results.txt` (cut planner prototype,
  look-alike calibration, ffmpeg checks). The scratchpad can be cleared: the numbers that matter are copied above.
- `youtuber/BIBLE.md`, `youtuber/ARCHITECTURE.md` (the script side); `dyatlov_check/FIX-PLAN.md`,
  `dyatlov_check/voice/VOICE-FINDINGS.md` (the first video's review).
