"""Music bank builder: ACE-Step 1.5 beds, checked by CLAP + DSP, kept as FLAC with an index.

Runs ONLY inside the music sidecar venv (.tools/music-venv), never in the app's own .venv, and is not
imported by the app. From the yt_shorts folder (Git Bash):

    .tools/music-venv/Scripts/python.exe -I tools/music_bank_build.py --selftest      # no GPU, no model
    .tools/music-venv/Scripts/python.exe -I tools/music_bank_build.py --dry-run       # what would be made
    .tools/music-venv/Scripts/python.exe -I tools/music_bank_build.py --overnight --stop-at 07:00   # the night
    .tools/music-venv/Scripts/python.exe -I tools/music_bank_build.py --mood dread --limit-briefs 3

For every brief in tools/music_briefs.json that is not done yet:
  1. wait until the shared GPU is idle enough (nvidia-smi; never compete with another process);
  2. make N seeded candidates with ACE-Step 1.5 (lyrics "[Instrumental]", planner off, CPU offload on,
     the model's own peak normalisation off);
  3. trim the silent/fading tail, cut the lows of a sub-heavy bed (a low shelf at 200 Hz, so it is heard on a
     phone and leaves room for a low voice), lift the stretches where the music all but stops, then measure loudness (BS.1770), true peak, silence gaps,
     spectral brightness, 80-500 Hz energy, a 200 Hz high-pass phone check, drum-like transients, beat pulse
     and a loop/cross-fade point;
  4. score it with CLAP on the CPU against the brief and negatives (voice, drums, upbeat pop, dance, rock); a bed
     with a sung or sweet spot is cut to its longest clean stretch (80 s or more) and judged again;
  5. keep the passing ones as 48 kHz 16-bit stereo FLAC in assets/music_bank/<mood>/, each stored as its own
     seamless loop at the app's bed level (-18.2 LUFS, true peak <= -1 dBTP), and add them to
     assets/music_bank/index.json.

Files in the bank folder:
  index.json          the bank, read by the app side (musicbank.py). This builder only ADDS entries; for an
                      id that is already there it refreshes the measurements but keeps 'status' and any
                      key the app added. Written atomically (temp file + os.replace) under index.lock.
  index.lock          short-lived lock around the read-modify-write of index.json: a file made with
                      O_CREAT|O_EXCL holding {"pid", "time"}; stale when the pid is gone or it is over
                      120 s old. The app side should take the same lock when it reserves or uses beds.
  build_state.json    resume state: every candidate tried, per brief, with its result and reasons.
  logs/build.log      this builder's log (logs/acestep.log is the model's own log).
  logs/rejects.jsonl  one line per rejected candidate with its measurements.
  logs/spotcheck-*.txt  10 random beds kept in a run, for the owner to listen to.
  _rejects/<mood>/    the first few rejected candidates, kept for listening (--keep-rejects N).
  STOP                create this file to stop a running build after the current candidate.
assets/.gpu-music.lock  only one builder at a time.

Loop convention (index 'loop'): play to loop.end_s; over the last crossfade_s seconds before end_s,
equal-power cross-fade into [start_s, start_s + crossfade_s], then carry on from start_s + crossfade_s.

Exit codes: 0 finished (or nothing to do), 2 stopped early (time, STOP file, Ctrl+C: run again to resume),
3 GPU stayed busy past the wait limit or was taken (run again later), 4 another builder holds the lock, 1 error.
--overnight runs the builder as a child process again and again (a busy GPU, a crash or a stuck child is retried).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal as sps

PROJECT = Path(__file__).resolve().parents[1]
TOOLS = PROJECT / '.tools'
MODELS = TOOLS / 'models'
ACE_DIR = MODELS / 'acestep15'
ACE_SRC = TOOLS / 'src' / 'ACE-Step-1.5'
CLAP_DIR = MODELS / 'clap'
DEFAULT_BANK = PROJECT / 'assets' / 'music_bank'
DEFAULT_BRIEFS = PROJECT / 'tools' / 'music_briefs.json'
GPU_LOCK = PROJECT / 'assets' / '.gpu-music.lock'

SR = 48000
LYRICS = '[Instrumental]'
MIB = 2 ** 20
log = logging.getLogger('music_bank')

LICENCE = {
    'weights': 'MIT (huggingface.co/ACE-Step/Ace-Step1.5)',
    'outputs': 'ACE-Step 1.5 weights MIT; model card: generated music may be used commercially',
    'card_quote': 'You can strictly use the generated music for commercial purposes.',
    'card_copy': '.tools/models/LICENSES/ACE-Step_Ace-Step1.5_model_card.md',
    'code': 'MIT (github.com/ACE-Step/ACE-Step-1.5)',
    'text_encoder': 'Qwen3-Embedding-0.6B, Apache-2.0',
    'scorer': 'laion/larger_clap_music_and_speech, Apache-2.0, used only to score',
}

# --------------------------------------------------------------------------------------------------
# Brief vocabulary (fixed words only: no artist names, song titles or "in the style of"; plan 4.2/10.A4).
# Captions carry no negations: the turbo model ignores guidance, and "no drums" tends to ADD drums. They
# describe only what should be heard: instruments, tempo, mode, texture.
# Every mood of the app's music families (longform.MUSIC_FAMILIES, owner rule 10) has briefs; the fear moods
# get the most (the channel's main niche), and they are built first.
# --------------------------------------------------------------------------------------------------
APP_FAMILIES = {   # a copy of longform.MUSIC_FAMILIES (this builder never imports the app)
    'fear': ('dread', 'eerie', 'suspense', 'case_file', 'cold', 'folk_ritual'),
    'history': ('epic_history', 'dramatic'),
    'science': ('wonder', 'curious_light'),
    'finance_tech': ('tech_pulse', 'curious_light'),
    'motivation': ('inspiring',),
    'sleep': ('sleep_ambient', 'chill_lofi'),
    'fun': ('upbeat', 'quirky'),
    'sad': ('emotional_piano',),
    'general': ('curious_light', 'dramatic', 'inspiring'),
}
FEAR_MOODS = APP_FAMILIES['fear'] + ('ending',)      # 'ending': the plan's old closing cue (no new briefs)
# Quality-gate profile of each mood: 'fear' must sound dark and beatless, 'calm' soft and beatless,
# 'rhythmic' may have a beat and drums (upbeat, tech, lofi, epic).
GATE_PROFILE = {
    **{mood: 'fear' for mood in FEAR_MOODS},
    'wonder': 'calm', 'sleep_ambient': 'calm', 'emotional_piano': 'calm', 'chill': 'calm', 'mysterious': 'calm',
    'epic_history': 'rhythmic', 'dramatic': 'rhythmic', 'curious_light': 'rhythmic', 'tech_pulse': 'rhythmic',
    'inspiring': 'rhythmic', 'chill_lofi': 'rhythmic', 'upbeat': 'rhythmic', 'quirky': 'rhythmic',
}
CALM_MOODS = tuple(m for m, p in GATE_PROFILE.items() if p == 'calm')
RHYTHMIC_MOODS = tuple(m for m, p in GATE_PROFILE.items() if p == 'rhythmic')
# Moods allowed to sound dark (no 'too dark' check); every other non-fear mood must not read as horror.
DARK_OK = ('dramatic', 'epic_history', 'mysterious', 'emotional_piano')
FEAR_SETTINGS = ('sea', 'forest', 'rural', 'house', 'institution', 'industrial', 'snow', 'desert',
                 'city-night', 'church')
CALM_SETTINGS = ('nature', 'ocean', 'night-sky', 'city', 'studio')

MOOD_TEXT = {
    'dread': 'dark ambient horror film score, ominous, menacing and heavy, slow brooding dread',
    'eerie': 'dark ambient horror film score, ominous, menacing and eerie, unsettling dissonant unease',
    'suspense': 'dark ambient horror film score, ominous, menacing and tense, brooding suspense, restless low tension',
    'case_file': 'dark ambient true crime film score, ominous, menacing and grim, brooding investigative tension',
    'cold': 'dark ambient horror film score, ominous, menacing and bleak, frozen desolate dread',
    'folk_ritual': 'dark folk horror ambient drone, ancient and ominous, old-world droning, eerie and menacing',
    'ending': 'somber dark ambient coda, mournful, grim and resigned',
    'epic_history': 'epic cinematic orchestral documentary score, grand and heroic, powerful and majestic',
    'dramatic': 'dramatic cinematic orchestral underscore, emotional and intense, serious and building',
    'wonder': 'awe-inspiring ambient documentary music, wonder and discovery, bright and spacious',
    'curious_light': 'light curious documentary background music, playful, warm and inquisitive',
    'tech_pulse': 'modern electronic technology background music, focused, sleek and forward-moving',
    'inspiring': 'uplifting inspiring cinematic background music, hopeful, warm and building',
    'sleep_ambient': 'calm sleep ambient music, peaceful, soothing and gentle, very slow',
    'chill_lofi': 'chill lofi hip hop background music, mellow, relaxed and cozy',
    'upbeat': 'upbeat happy background music, bright, energetic and fun',
    'quirky': 'quirky playful comedic background music, bouncy, light and cheeky',
    'emotional_piano': 'emotional sad piano music, melancholic, tender and reflective',
    'chill': 'calm warm ambient background music, soft, gentle and relaxed',
    'mysterious': 'mysterious ambient documentary underscore, curious, soft and atmospheric',
}
CLAP_MOOD = {
    'dread': 'dark ominous horror film score',
    'eerie': 'eerie dark ambient horror soundscape',
    'suspense': 'tense dark suspense film score',
    'case_file': 'dark tense true crime documentary music',
    'cold': 'cold bleak dark ambient music',
    'folk_ritual': 'dark folk horror ritual drone music',
    'ending': 'slow sad dark ambient music',
    'epic_history': 'epic orchestral film score',
    'dramatic': 'dramatic cinematic orchestral music',
    'wonder': 'bright ambient music full of wonder',
    'curious_light': 'light playful documentary background music',
    'tech_pulse': 'modern electronic background music',
    'inspiring': 'uplifting inspiring cinematic music',
    'sleep_ambient': 'calm peaceful sleep music',
    'chill_lofi': 'chill lofi hip hop music',
    'upbeat': 'upbeat happy background music',
    'quirky': 'quirky playful comedic music',
    'emotional_piano': 'sad emotional piano music',
    'chill': 'calm relaxing ambient background music',
    'mysterious': 'mysterious ambient documentary music',
}
# palette name -> (caption words, CLAP words, instruments). Fear palettes have no choir or voice-like pad
# (the pilot's 'choir-like pad' beds read as singing to CLAP), and no 'sub-bass' (pilot 2: those beds lost
# 15-16 dB through a phone's 200 Hz high-pass).
PALETTE = {
    'drone': ('sustained dark drone with gritty midrange overtones, slowly evolving dark textures', 'a low drone',
              ['dark drone', 'dark textures']),
    'strings': ('slow sustained low strings, dissonant cello and double bass clusters', 'low strings',
                ['cello', 'double bass']),
    'piano-sparse': ('sparse dissonant low piano notes, ominous, long dark reverb', 'sparse piano',
                     ['piano', 'low pad']),
    'metallic': ('bowed metal resonance and distant metallic scrapes', 'metallic textures', ['bowed metal']),
    'wind-tones': ('hollow wind-like tones and airy dark noise swells', 'wind-like tones',
                   ['wind tones', 'noise swells']),
    'glass': ('cold dissonant glassy harmonics, eerie bowed glass over a low ominous hum', 'glassy harmonics',
              ['bowed glass', 'low hum']),
    'brass-drone': ('low muted brass drone, slow ominous swelling horns', 'low brass', ['muted brass', 'horns']),
    'tremolo': ('tense low string tremolo, restless cello and double bass shimmer', 'string tremolo', ['string tremolo']),
    'ticking': ('soft muted clock ticking texture over low strings', 'soft ticking', ['soft ticking', 'low strings']),
    'folk-drone': ('droning bowed fiddle and hurdy-gurdy-like drone, old wooden instruments', 'a folk drone',
                   ['bowed fiddle', 'hurdy-gurdy drone']),
    'warm-pad': ('warm soft synth pad, gentle slowly evolving chords', 'a warm pad', ['warm synth pad']),
    'soft-piano': ('soft felt piano, slow gentle notes with reverb', 'soft piano', ['felt piano']),
    'soft-strings': ('soft legato string ensemble, long gentle swells', 'soft strings', ['string ensemble']),
    'orchestra': ('full orchestra, soaring strings and bold brass', 'an orchestra', ['strings', 'brass']),
    'timpani': ('deep timpani rolls and big orchestral percussion', 'timpani', ['timpani', 'percussion']),
    'piano-strings': ('expressive piano with lush strings', 'piano and strings', ['piano', 'strings']),
    'shimmer': ('shimmering bell-like synths and airy pads', 'shimmering synths', ['bell synths', 'airy pads']),
    'pizzicato': ('playful pizzicato strings and soft marimba', 'pizzicato strings', ['pizzicato', 'marimba']),
    'arp': ('pulsing synth arpeggios over a clean steady beat', 'synth arpeggios', ['synth arpeggio', 'drum machine']),
    'synth-bass': ('deep clean synth bass and crisp electronic drums', 'electronic drums', ['synth bass', 'drums']),
    'rhodes': ('mellow jazzy electric piano with soft dusty drums', 'electric piano', ['electric piano', 'drums']),
    'vinyl-guitar': ('warm clean guitar and soft vinyl crackle', 'clean guitar', ['guitar']),
    'acoustic-guitar': ('bright strummed acoustic guitar, handclaps and light drums', 'acoustic guitar',
                        ['acoustic guitar', 'claps']),
    'ukulele': ('cheerful ukulele and glockenspiel with whistle-like synth', 'ukulele', ['ukulele', 'glockenspiel']),
    'bassoon': ('bouncy bassoon, pizzicato and woodblock', 'bassoon', ['bassoon', 'woodblock']),
    'solo-piano': ('slow gentle solo piano, soft sustain pedal', 'solo piano', ['piano']),
    'cello-solo': ('tender solo cello over soft piano chords', 'solo cello', ['cello', 'piano']),
    'pad-swell': ('slow warm pad swells and soft distant bells', 'soft pads', ['pad', 'bells']),
}
SETTING_TEXT = {
    'sea': 'cold sea wind tones, distant low swells like a foghorn',
    'forest': 'dark forest night atmosphere, hollow wooden resonance',
    'rural': 'lonely rural night atmosphere, faint distant tones',
    'house': 'old empty house atmosphere, muffled room resonance',
    'institution': 'abandoned institution atmosphere, cold electric hum',
    'industrial': 'industrial drones, distant machinery resonance',
    'snow': 'frozen desolate wasteland, brittle icy resonance, cold still air',
    'desert': 'vast empty desert night, dry hollow wind',
    'city-night': 'empty city at night, distant hum of far traffic',
    'church': 'cavernous stone church reverb, low organ-like drone',
    'nature': 'open natural landscape, airy and spacious',
    'ocean': 'deep ocean atmosphere, slow watery swells',
    'night-sky': 'vast night sky, slow shimmering space ambience',
    'city': 'modern city atmosphere, smooth and clean',
    'studio': 'clean intimate studio sound, close and warm',
}
PULSE_TEXT = {'none': 'long sustained tones, slowly drifting ambient time', 'slow': 'slow soft low pulse',
              'beat': 'steady gentle groove'}
# Fear energies keep the menace in the words: the pilot's 'very quiet, minimal and sparse' beds read as
# 'relaxing peaceful' to CLAP (round 1, cold: dark 0.45).
ENERGY_TEXT = {1: 'sparse, uneasy and foreboding', 2: 'restrained, tense and foreboding', 3: 'slowly building menace',
               4: 'intense, dense and menacing low textures'}
BRIGHT_ENERGY_TEXT = {1: 'soft and light', 2: 'gentle and steady', 3: 'lively and building', 4: 'full and energetic'}
# No sparse piano in the fear moods: in pilot 2 every fear bed with it read as 'romantic warm' or 'relaxing
# peaceful' to CLAP (dark 0.35-0.73, 8 candidates of 8 rejected).
MOOD_PALETTES = {
    'dread': ('drone', 'strings', 'metallic', 'brass-drone', 'wind-tones'),
    'eerie': ('glass', 'wind-tones', 'metallic', 'drone'),
    'suspense': ('tremolo', 'strings', 'drone', 'brass-drone', 'metallic'),
    'case_file': ('metallic', 'drone', 'strings', 'ticking', 'tremolo'),
    'cold': ('wind-tones', 'glass', 'drone', 'strings'),
    'folk_ritual': ('folk-drone', 'drone', 'strings', 'wind-tones'),
    'ending': ('piano-sparse', 'strings', 'drone'),
    'epic_history': ('orchestra', 'timpani', 'brass-drone', 'strings'),
    'dramatic': ('piano-strings', 'orchestra', 'tremolo', 'timpani'),
    'wonder': ('shimmer', 'soft-piano', 'warm-pad', 'soft-strings'),
    'curious_light': ('pizzicato', 'soft-piano', 'vinyl-guitar', 'shimmer'),
    'tech_pulse': ('arp', 'synth-bass', 'shimmer', 'warm-pad'),
    'inspiring': ('piano-strings', 'orchestra', 'acoustic-guitar', 'shimmer'),
    'sleep_ambient': ('warm-pad', 'pad-swell', 'soft-piano', 'soft-strings'),
    'chill_lofi': ('rhodes', 'vinyl-guitar', 'soft-piano', 'warm-pad'),
    'upbeat': ('acoustic-guitar', 'ukulele', 'synth-bass', 'pizzicato'),
    'quirky': ('bassoon', 'pizzicato', 'ukulele', 'acoustic-guitar'),
    'emotional_piano': ('solo-piano', 'cello-solo', 'soft-strings', 'pad-swell'),
    'chill': ('warm-pad', 'soft-piano', 'soft-strings'),
    'mysterious': ('piano-sparse', 'drone', 'soft-strings', 'warm-pad'),
}
MOOD_ENERGIES = {'dread': (2, 3), 'eerie': (1, 2), 'suspense': (3, 4), 'case_file': (2, 3), 'cold': (1, 2),
                 'folk_ritual': (2, 3), 'ending': (1, 2), 'epic_history': (3, 4), 'dramatic': (2, 3),
                 'wonder': (1, 2), 'curious_light': (2, 3), 'tech_pulse': (2, 3), 'inspiring': (2, 3),
                 'sleep_ambient': (1, 1), 'chill_lofi': (1, 2), 'upbeat': (3, 4), 'quirky': (2, 3),
                 'emotional_piano': (1, 2), 'chill': (1, 2), 'mysterious': (1, 2)}
# Briefs per mood. Fear: 10 settings x this; other moods: this many briefs over their palettes. About 340
# briefs x 2 seeds, roughly 8-9 hours on the RTX 5050; the fear ones (2/3 of the grid) come first.
PER_SETTING = {'dread': 4, 'eerie': 4, 'suspense': 4, 'case_file': 4, 'cold': 3, 'folk_ritual': 3}
PER_MOOD = {'epic_history': 10, 'dramatic': 10, 'wonder': 10, 'curious_light': 10, 'tech_pulse': 10,
            'inspiring': 10, 'sleep_ambient': 10, 'chill_lofi': 10, 'upbeat': 10, 'quirky': 10,
            'emotional_piano': 10, 'chill': 6, 'mysterious': 6}
GRID_MOODS = tuple(PER_SETTING) + tuple(PER_MOOD)
MINOR_KEYS = ('D minor', 'C minor', 'E minor', 'A minor', 'F minor', 'G minor', 'B minor', 'F# minor',
              'C# minor', 'G# minor')
MAJOR_KEYS = ('F major', 'C major', 'G major', 'D major', 'A major', 'E major')
MINOR_MOODS = FEAR_MOODS + ('dramatic', 'epic_history', 'emotional_piano', 'mysterious')
# Tempo (bpm) range per mood, and the pulse the caption asks for.
MOOD_TEMPO = {'epic_history': (80, 96), 'dramatic': (66, 84), 'wonder': (60, 76), 'curious_light': (92, 108),
              'tech_pulse': (110, 124), 'inspiring': (80, 100), 'sleep_ambient': (50, 60), 'chill_lofi': (72, 86),
              'upbeat': (112, 126), 'quirky': (100, 118), 'emotional_piano': (60, 72), 'chill': (64, 80),
              'mysterious': (60, 72)}
# Palettes that play separate notes: their note onsets are not drum hits (pilot 2: a sparse piano gave 10-15
# 'hits' a minute), so such a brief is held to the slow-pulse hit limit; the beat check stays as it is.
NOTE_PALETTES = ('piano-sparse',)
NEGATION = re.compile(r'\b(no|not|without|non|never|none|style of)\b', re.I)

# CLAP labels. The voice group is summed per 10 s window (reject if it beats clap_max_voice anywhere).
NEGATIVES = ('singing voice', 'vocals', 'speech', 'drums', 'upbeat happy pop', 'electronic dance', 'rock music')
VOICE_LABELS = ('singing voice', 'vocals', 'speech')
NEGATIVES_BY_PROFILE = {
    'fear': NEGATIVES,
    'calm': VOICE_LABELS + ('drums', 'dark scary horror music', 'rock music', 'electronic dance'),
    'rhythmic': VOICE_LABELS + ('dark scary horror music', 'heavy metal'),
}
# The dark/ominous check: a second CLAP softmax over these two groups alone, per 10 s window. A fear bed must
# read as dark (the pilot's failures read as 'relaxing peaceful' or 'upbeat'); a bright mood must not read as
# horror. The app's own synthesized fear beds score 1.00 dark, its upbeat and chill beds 0.02-0.03.
DARK_LABELS = ('dark ominous music', 'scary horror film music', 'tense suspenseful film score',
               'eerie unsettling ambient music')
BRIGHT_LABELS = ('upbeat happy music', 'cheerful bright pop music', 'energetic electronic dance music',
                 'rock music with drums', 'relaxing peaceful music', 'romantic warm music')

# Quality gates per profile (plan 4.4; the loudness gate applies to the stored, normalised bed).
GATES = {
    'fear': dict(min_seconds=90.0, max_transients_per_min=6.0, max_transients_slow=30.0, max_centroid_hz=2200.0,
                 min_low_band_db=-12.0, max_hp200_drop_db=12.0, max_beat_none=0.5, max_beat_slow=0.85,
                 max_dropout_s=1.5, max_quiet_s=1.5, min_lufs=-30.0, max_lufs=-16.0, max_true_peak_db=-1.0, min_raw_lufs=-50.0,
                 max_clip_runs=2, min_seam_corr=0.8, max_seam_level_db=3.0, max_seam_shape_db=4.0,
                 max_seam_dip_db=3.0, clap_max_voice=0.15, clap_min_margin=0.0, clap_min_fit=-1.0,
                 clap_min_dark=0.8, clap_min_dark_window=0.4, clap_max_dark=1.0),
}
GATES['calm'] = {**GATES['fear'], 'max_transients_per_min': 30.0, 'max_transients_slow': 30.0,
                 'max_centroid_hz': 3500.0, 'max_beat_none': 0.6, 'max_hp200_drop_db': 14.0,
                 'clap_min_dark': 0.0, 'clap_min_dark_window': 0.0, 'clap_max_dark': 0.4}
GATES['rhythmic'] = {**GATES['calm'], 'max_transients_per_min': 1e9, 'max_transients_slow': 1e9,
                     'max_centroid_hz': 5000.0, 'max_beat_none': 1.0, 'max_beat_slow': 1.0, 'min_low_band_db': -18.0,
                     'max_hp200_drop_db': 15.0}


def family(brief: dict) -> str:
    """The quality-gate profile of a brief: 'fear', 'calm' or 'rhythmic'."""
    fam = brief.get('family')
    if fam in GATES:
        return fam
    return GATE_PROFILE.get(brief.get('mood'), 'calm')


def app_family(mood: str) -> str:
    """The app's music family a mood belongs to first (fear, history, science...)."""
    return next((fam for fam, moods in APP_FAMILIES.items() if mood in moods), 'fear' if mood in FEAR_MOODS
                else 'general')


def _caption(*parts) -> str:
    return ', '.join(part for part in parts if part)


def make_briefs() -> list[dict]:
    """The built-in grid: the fear moods x 10 settings x 3-4 palette/energy combos, then 6-10 briefs for every
    other mood of the app's music families. Fear briefs first (the builder also builds them first)."""
    briefs: list[dict] = []
    for mood in PER_SETTING:
        pals, energies = MOOD_PALETTES[mood], MOOD_ENERGIES[mood]
        for si, setting in enumerate(FEAR_SETTINGS):
            for j in range(PER_SETTING[mood]):
                p1 = pals[(si + j) % len(pals)]
                p2 = pals[(si + 2 * j + 1) % len(pals)]
                if p2 == p1:
                    p2 = pals[(si + j + 1) % len(pals)]
                energy = energies[(si + j) % len(energies)]
                pulse = 'slow' if 'ticking' in (p1, p2) else 'none'
                key = MINOR_KEYS[(si * 3 + j + len(briefs)) % len(MINOR_KEYS)]
                tempo = 60 + ((si + 2 * j) % 5) * 3 if pulse == 'slow' else 48 + ((si + j) % 4) * 3
                caption = _caption(MOOD_TEXT[mood], PALETTE[p1][0], PALETTE[p2][0], SETTING_TEXT[setting],
                                   PULSE_TEXT[pulse], ENERGY_TEXT[energy], 'instrumental', key,
                                   f'slow tempo, {tempo} bpm', 'dark cinematic horror atmosphere throughout')
                briefs.append(_brief(mood, f'{mood}-{setting}-{j + 1:02d}', setting, p1, p2, pulse, energy, tempo,
                                     key, caption))
    for mood, count in PER_MOOD.items():
        pals, energies = MOOD_PALETTES[mood], MOOD_ENERGIES[mood]
        low, high = MOOD_TEMPO[mood]
        keys = MINOR_KEYS if mood in MINOR_MOODS else MAJOR_KEYS
        rhythmic = GATE_PROFILE[mood] == 'rhythmic'
        for j in range(count):
            p1 = pals[j % len(pals)]
            p2 = pals[(j // len(pals) + j + 1) % len(pals)]
            if p2 == p1:
                p2 = pals[(j + 2) % len(pals)]
            energy = energies[j % len(energies)]
            pulse = 'beat' if rhythmic else 'none'
            key = keys[(j * 5 + len(briefs)) % len(keys)]
            tempo = low + (j * 7) % (high - low + 1)
            setting = CALM_SETTINGS[j % len(CALM_SETTINGS)] if mood in ('wonder', 'sleep_ambient', 'chill',
                                                                          'mysterious') else ''
            caption = _caption(MOOD_TEXT[mood], PALETTE[p1][0], PALETTE[p2][0], SETTING_TEXT.get(setting, ''),
                               PULSE_TEXT[pulse], BRIGHT_ENERGY_TEXT[energy], 'instrumental', key, f'{tempo} bpm',
                               'background music for a video')
            briefs.append(_brief(mood, f'{mood}-{j + 1:02d}', setting or None, p1, p2, pulse, energy, tempo, key,
                                 caption))
    return briefs


def _brief(mood, bid, setting, p1, p2, pulse, energy, tempo, key, caption) -> dict:
    return {
        'id': bid, 'mood': mood, 'family': GATE_PROFILE[mood], 'music_family': app_family(mood),
        'priority': 0 if mood in FEAR_MOODS else 1, 'setting': setting, 'palette': [p1, p2],
        'instruments': list(dict.fromkeys(PALETTE[p1][2] + PALETTE[p2][2])), 'pulse': pulse,
        'onsets': 'notes' if p1 in NOTE_PALETTES or p2 in NOTE_PALETTES else 'smooth', 'energy': energy,
        'tempo': tempo, 'key': key, 'caption': caption,
        'clap_text': f'{CLAP_MOOD[mood]} with {PALETTE[p1][1]} and {PALETTE[p2][1]}',
        'tags': [t for t in (mood, setting, p1, p2, f'pulse-{pulse}', f'energy-{energy}') if t],
    }


def briefs_document(briefs: list[dict]) -> dict:
    return {
        'version': 2,
        'about': ('Music briefs for tools/music_bank_build.py (ACE-Step 1.5, lyrics "[Instrumental]"). '
                  'Fixed vocabulary only, no negations in captions (the turbo model ignores guidance and '
                  'tends to add what a "no X" names): they describe instruments, tempo, mode and texture. '
                  'Every mood of the app\'s music families has briefs, fear moods the most; priority 0 is '
                  'built first. family = quality-gate profile (fear / calm / rhythmic), music_family = the '
                  'app family. Regenerate with --write-briefs. Editing a brief changes its signature, so it '
                  'is built again under a new bed id.'),
        'defaults': {'seconds': 150, 'candidates': 2, 'lyrics': LYRICS},
        'vocabulary': {'app_families': APP_FAMILIES, 'fear_moods': FEAR_MOODS, 'calm_moods': CALM_MOODS,
                       'rhythmic_moods': RHYTHMIC_MOODS, 'fear_settings': FEAR_SETTINGS,
                       'calm_settings': CALM_SETTINGS, 'palettes': sorted(PALETTE), 'pulse': sorted(PULSE_TEXT),
                       'energy': sorted(ENERGY_TEXT)},
        'briefs': briefs,
    }


def load_briefs(path: Path) -> tuple[list[dict], dict]:
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    briefs = doc['briefs'] if isinstance(doc, dict) else doc
    seen: set[str] = set()
    for b in briefs:
        for k in ('id', 'mood', 'caption', 'clap_text'):
            if not b.get(k):
                raise ValueError(f'brief {b.get("id")!r} has no {k!r}')
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', b['id']) or not re.fullmatch(r'[a-z0-9_-]{1,32}', b['mood']):
            raise ValueError(f'brief id/mood must be lower-case letters, digits, - or _: {b["id"]!r}')
        if b['id'] in seen:
            raise ValueError(f'duplicate brief id {b["id"]!r}')
        seen.add(b['id'])
        if len(b['caption']) >= 512:
            raise ValueError(f'brief {b["id"]!r}: caption must be under 512 characters')
        if NEGATION.search(b['caption']):
            log.warning('brief %s: caption has a negation/"style of" (the turbo model may add what it names)', b['id'])
    return briefs, (doc.get('defaults', {}) if isinstance(doc, dict) else {})


def brief_sig(b: dict) -> str:
    keys = ('mood', 'caption', 'clap_text', 'tempo', 'key', 'pulse')
    return hashlib.sha1(json.dumps({k: b.get(k) for k in keys}, sort_keys=True).encode()).hexdigest()[:6]


def brief_seeds(b: dict, n: int) -> list[int]:
    base = zlib.crc32(b['id'].encode()) & 0x7FFFFFFF
    return [(base + 7919 * k) % 2 ** 31 for k in range(n)]


def bed_id(b: dict, sig: str, seed: int) -> str:
    return f'{b["id"]}-{sig}-s{seed}'


# --------------------------------------------------------------------------------------------------
# Signal checks (numpy/scipy, 48 kHz, x shaped (samples, channels) float32)
# --------------------------------------------------------------------------------------------------
_K1 = (np.array([1.53512485958697, -2.69169618940638, 1.19839281085285]),
       np.array([1.0, -1.69065929318241, 0.73248077421585]))
_K2 = (np.array([1.0, -2.0, 1.0]), np.array([1.0, -1.99004745483398, 0.99007225036621]))


def as_stereo(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return np.ascontiguousarray(x[:, :2])


def loudness_lufs(x: np.ndarray) -> float:
    """Integrated loudness, ITU-R BS.1770-4 (K-weighting coefficients for 48 kHz, gated)."""
    y = sps.lfilter(*_K2, sps.lfilter(*_K1, x.astype(np.float64), axis=0), axis=0)
    p = (y ** 2).sum(axis=1)
    blk, hop = int(0.4 * SR), int(0.1 * SR)
    if len(p) < blk:
        return float('-inf')
    c = np.concatenate([[0.0], np.cumsum(p)])
    starts = np.arange(0, len(p) - blk + 1, hop)
    z = (c[starts + blk] - c[starts]) / blk
    lk = -0.691 + 10 * np.log10(z + 1e-20)
    gated = z[lk > -70]
    if not len(gated):
        return float('-inf')
    rel = -0.691 + 10 * np.log10(gated.mean()) - 10
    g2 = z[(lk > -70) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(g2.mean()))


def true_peak_db(x: np.ndarray, chunk: int = SR * 10, pad: int = 64) -> float:
    peak = float(np.abs(x).max()) if len(x) else 0.0
    for c in range(x.shape[1]):
        ch = x[:, c].astype(np.float64)
        for i in range(0, len(ch), chunk):
            seg = ch[max(0, i - pad): i + chunk + pad]
            if len(seg) > 8:
                peak = max(peak, float(np.abs(sps.resample_poly(seg, 4, 1)).max()))
    return float(20 * np.log10(peak + 1e-12))


def frame_db(x: np.ndarray, hop_s: float = 0.05) -> np.ndarray:
    w = int(hop_s * SR)
    n = len(x) // w
    if n == 0:
        return np.array([-120.0])
    e = (x[:n * w].astype(np.float64) ** 2).reshape(n, w, -1).mean(axis=1).max(axis=1)
    return 10 * np.log10(e + 1e-12)


def _fade(y: np.ndarray, fin_s: float, fout_s: float) -> None:
    a, b = min(len(y), int(fin_s * SR)), min(len(y), int(fout_s * SR))
    if a:
        y[:a] *= np.linspace(0, 1, a, dtype=np.float32)[:, None]
    if b:
        y[-b:] *= np.linspace(1, 0, b, dtype=np.float32)[:, None]


def trim(x: np.ndarray, tail_drop_db: float = 6.0, head_drop_db: float = 30.0) -> tuple[np.ndarray, dict]:
    """Cut leading silence and the model's fade-out/silent tail (it writes a whole piece with an ending)."""
    hop = 0.05
    db = frame_db(x, hop)
    loud = db[db > db.max() - 60]
    ref = float(np.median(loud)) if len(loud) else float(db.max())
    k = max(1, int(1.0 / hop))
    sm = 10 * np.log10(np.convolve(10 ** (db / 10), np.ones(k) / k, mode='same') + 1e-12)
    head = np.nonzero(db >= ref - head_drop_db)[0]
    tail = np.nonzero(sm >= ref - tail_drop_db)[0]
    if not len(head) or not len(tail) or tail[-1] <= head[0]:
        return x[:0].copy(), {'trim_head_s': 0.0, 'trim_tail_s': round(len(x) / SR, 2), 'level_ref_db': round(ref, 1)}
    a = int(head[0] * hop * SR)
    b = min(len(x), int((tail[-1] + 1) * hop * SR))
    y = x[a:b].copy()
    _fade(y, 0.02, 0.05)
    return y, {'trim_head_s': round(a / SR, 2), 'trim_tail_s': round((len(x) - b) / SR, 2), 'level_ref_db': round(ref, 1)}


def normalise(x: np.ndarray, target_lufs: float, tp_ceiling_db: float) -> tuple[np.ndarray, float]:
    lufs, tp = loudness_lufs(x), true_peak_db(x)
    if not np.isfinite(lufs):
        return x, 0.0
    gain = target_lufs - lufs
    if tp + gain > tp_ceiling_db:
        gain = tp_ceiling_db - tp
    return (x * np.float32(10 ** (gain / 20))).astype(np.float32), float(gain)


def hp200_drop_db(y: np.ndarray) -> float:
    """How many dB quieter a bed is through a phone speaker (a 200 Hz high-pass)."""
    m = y.mean(axis=1).astype(np.float64)
    sos = sps.butter(4, 200, 'highpass', fs=SR, output='sos')
    rms = float(np.sqrt(np.mean(m ** 2))) + 1e-12
    return float(20 * np.log10(rms / (float(np.sqrt(np.mean(sps.sosfilt(sos, m) ** 2))) + 1e-12)))


def low_shelf(y: np.ndarray, gain_db: float, f0: float = 200.0) -> np.ndarray:
    """A low shelf (RBJ biquad, slope 1): gain_db below f0, nothing above."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    cw, alpha = np.cos(w0), np.sin(w0) / 2 * np.sqrt(2.0)
    k = 2 * np.sqrt(a) * alpha
    b = np.array([a * ((a + 1) - (a - 1) * cw + k), 2 * a * ((a - 1) - (a + 1) * cw), a * ((a + 1) - (a - 1) * cw - k)])
    d = np.array([(a + 1) + (a - 1) * cw + k, -2 * ((a - 1) + (a + 1) * cw), (a + 1) + (a - 1) * cw - k])
    return sps.lfilter(b / d[0], d / d[0], y.astype(np.float64), axis=0).astype(np.float32)


def rebalance(y: np.ndarray, over_db: float = 10.0, to_db: float = 8.0, max_cut_db: float = 12.0) -> tuple[np.ndarray, float]:
    """Master a sub-heavy bed. The model likes to put a dark bed's energy under 200 Hz (pilot 2: 12-16 dB lost
    through a phone's high-pass), where a phone plays nothing and the narrator's low voice sits. When the 200 Hz
    high-pass takes more than over_db away, a low shelf at 200 Hz brings that to about to_db. Returns the bed and
    the cut in dB (0 = untouched); a bed that needs more than max_cut_db stays too sub-heavy and is rejected."""
    drop = hp200_drop_db(y)
    if drop <= over_db:
        return y, 0.0
    cut, out = 0.0, y
    for _ in range(4):
        cut = min(max_cut_db, cut + max(0.5, drop - to_db))
        out = low_shelf(y, -cut)
        drop = hp200_drop_db(out)
        if drop <= to_db + 0.5 or cut >= max_cut_db:
            break
    return out, round(cut, 2)


def slow_level(y: np.ndarray, hop_s: float = 0.1, smooth: int = 5) -> np.ndarray:
    """Level in dB every hop_s seconds, averaged over smooth hops (0.5 s): what an ear follows, not each note."""
    hop = int(SR * hop_s)
    n = len(y) // hop
    if n < smooth:
        return np.zeros(0)
    p = (y[:n * hop].reshape(n, hop, -1).astype(np.float64) ** 2).mean(axis=(1, 2))
    p = np.convolve(np.pad(p, smooth // 2, mode='edge'), np.ones(smooth) / smooth, 'valid')
    return 10 * np.log10(p + 1e-12)


def longest_quiet_s(y: np.ndarray, under_db: float = 15.0) -> float:
    """The longest stretch (seconds) more than under_db below the bed's typical level: a listener hears it as
    the music stopping (owner rule 8: music from the first second to the last, dips of at most 15-18 dB)."""
    level = slow_level(y)
    longest = run = 0
    for quiet in level < (np.median(level) - under_db if len(level) else 0):
        run = run + 1 if quiet else 0
        longest = max(longest, run)
    return round(longest * 0.1, 2)


def ride(y: np.ndarray, floor_db: float = 8.0, max_boost_db: float = 14.0) -> tuple[np.ndarray, float]:
    """Hold the bed up where the model lets a phrase die away (pilot 2: passed beds had 2-6 s more than 20 dB
    down, which sounds like the music stopping). Wherever the slow level falls more than floor_db under the
    typical level a smooth gain lifts it back towards that, by at most max_boost_db. The rest is untouched.
    Returns the bed and the largest boost in dB; a real hole stays too quiet and is rejected (max_quiet_s)."""
    level = slow_level(y)
    if not len(level):
        return y, 0.0
    boost = np.clip(np.median(level) - floor_db - level, 0.0, max_boost_db)
    if boost.max() < 0.5:
        return y, 0.0
    win = np.hanning(13)[1:-1]                        # about 1 s: the lift fades in and out, no pumping
    boost = np.convolve(np.pad(boost, 5, mode='edge'), win / win.sum(), 'valid')
    at = (np.arange(len(boost)) + 0.5) * int(SR * 0.1)
    gain = 10 ** (np.interp(np.arange(len(y)), at, boost) / 20)
    return (y * gain[:, None]).astype(np.float32), round(float(boost.max()), 2)


def clip_runs(x: np.ndarray, run: int = 4) -> int:
    """Flat-topped runs of >= `run` samples at the peak (the model output is float; only clamping makes these)."""
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak < 0.98:
        return 0
    hot = (np.abs(x) >= 0.999 * peak).any(axis=1).astype(np.int8)
    d = np.diff(np.concatenate([[0], hot, [0]]))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return int(((ends - starts) >= run).sum())


def analyse(y: np.ndarray) -> dict:
    """Brightness, phone audibility, transients, pulse and gaps of a (trimmed) bed."""
    m = y.mean(axis=1).astype(np.float32)
    dur = len(m) / SR
    f, P = sps.welch(m, SR, nperseg=8192)
    tot = float(P.sum()) + 1e-30

    def band(lo, hi):
        return float(P[(f >= lo) & (f < hi)].sum()) + 1e-30

    fr, _, S = sps.stft(m, SR, nperseg=4096, noverlap=2048)
    S = np.abs(S) ** 2
    fe = S.sum(axis=0)
    keep = fe > fe.max() * 1e-6
    cent = (fr[:, None] * S).sum(axis=0) / (fe + 1e-30)
    cent_med = float(np.median(cent[keep])) if keep.any() else 0.0
    del S
    sos = sps.butter(4, 200, 'highpass', fs=SR, output='sos')
    rms = float(np.sqrt(np.mean(m.astype(np.float64) ** 2))) + 1e-12
    rms_hp = float(np.sqrt(np.mean(sps.sosfilt(sos, m).astype(np.float64) ** 2))) + 1e-12
    # transients: 50 ms frames standing 6 dB over their 2 s local median (drum hits, knocks)
    edb = frame_db(y, 0.05)
    k = 41 if len(edb) >= 41 else max(1, (len(edb) // 2) * 2 - 1)
    prom = edb - sps.medfilt(edb, k)
    tr = np.nonzero(prom > 6)[0]
    events = int(np.sum(np.diff(np.concatenate([[-10], tr])) > 2))
    # pulse: periodicity of bumps standing 2+ dB over the local level. Smooth swells do not count, repeated
    # hits do; the 2 dB floor ignores the tiny frame-energy ripple of a steady low drone (55 Hz in 50 ms frames).
    on = np.maximum(0.0, prom - 2.0)
    beat = beat_lag = 0.0
    if np.count_nonzero(on) >= 4:
        on = on - on.mean()
        ac = np.correlate(on, on, 'full')[len(on) - 1:]
        ac = ac / (ac[0] + 1e-12)
        lags = np.arange(len(ac)) * 0.05
        sel = (lags >= 0.3) & (lags <= 1.5)
        if sel.any():
            beat, beat_lag = float(ac[sel].max()), float(lags[sel][ac[sel].argmax()])
    # dropouts: frames 35 dB under the typical level
    sil = edb < (np.median(edb) - 35)
    longest = run = 0
    for s in sil:
        run = run + 1 if s else 0
        longest = max(longest, run)
    return {
        'centroid_hz_median': round(cent_med, 1),
        'rel_80_500_db': round(10 * np.log10(band(80, 500) / tot), 2),
        'rel_20_80_db': round(10 * np.log10(band(20, 80) / tot), 2),
        'rel_4k_up_db': round(10 * np.log10(band(4000, 24000) / tot), 2),
        'hp200_drop_db': round(20 * np.log10(rms / rms_hp), 2),
        'transients_per_min': round(events / max(dur, 1e-6) * 60, 2),
        'beat_autocorr': round(beat, 3), 'beat_period_s': round(beat_lag, 2),
        'longest_dropout_s': round(longest * 0.05, 2), 'longest_quiet_s': longest_quiet_s(y),
    }


def _zero_cross(m: np.ndarray, i: int, radius: int) -> int:
    a, b = max(1, i - radius), min(len(m) - 1, i + radius)
    if b <= a:
        return i
    seg = m[a - 1:b + 1]
    zc = np.nonzero((seg[:-1] <= 0) & (seg[1:] > 0))[0] + a
    return int(zc[np.argmin(np.abs(zc - i))]) if len(zc) else i


def find_loop(y: np.ndarray, crossfade_s: float = 4.0, head_max_s: float | None = None, tail_span_s: float = 30.0,
              min_loop_s: float = 60.0, step_s: float = 0.25, top_k: int = 40, max_dip_db: float = 2.0,
              align_ms: float = 25.0) -> dict | None:
    """Best loop: the window after `start` should sound like the window before `end` (spectral shape and
    level over 24 log bands, 60 Hz-12 kHz). The start may sit up to 40% in, past a quiet intro (the intro
    then plays once). Both points snap to an upward zero crossing (within 5 ms); the end is then nudged (+-25 ms)
    into phase with the start, and the app's equal-power cross-fade is rendered: of the top_k spectral matches the
    best-scoring one without a hole (seam_dip_db <= max_dip_db) wins, else the one with the smallest hole."""
    m = y.mean(axis=1).astype(np.float32)
    dur = len(m) / SR
    if dur < min_loop_s + crossfade_s:
        return None
    hop, nfft = int(0.05 * SR), 4096
    f, _, Z = sps.stft(m, SR, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    del Z
    edges = np.geomspace(60, 12000, 25)
    B = np.stack([P[(f >= lo) & (f < hi)].sum(axis=0) for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
    del P
    C = np.vstack([np.zeros((1, B.shape[1])), np.cumsum(B, axis=0)])
    nf = B.shape[0]

    def win(a_s, b_s):
        ka = int(np.clip(round(a_s * SR / hop), 0, nf - 1))
        kb = int(np.clip(round(b_s * SR / hop), ka + 1, nf))
        return (C[kb] - C[ka]) / (kb - ka)

    head_max = head_max_s if head_max_s is not None else max(20.0, 0.4 * dur)
    starts = np.arange(0.0, min(head_max, dur - min_loop_s - crossfade_s) + 1e-9, step_s)
    ends = np.arange(max(min_loop_s, dur - tail_span_s), dur + 1e-9, step_s)
    if not len(starts) or not len(ends):
        return None
    H = 10 * np.log10(np.stack([win(s, s + crossfade_s) for s in starts]) + 1e-20)
    T = 10 * np.log10(np.stack([win(e - crossfade_s, e) for e in ends]) + 1e-20)
    Hc, Tc = H - H.mean(1, keepdims=True), T - T.mean(1, keepdims=True)
    corr = (Hc / (Hc.std(1, keepdims=True) + 1e-9)) @ (Tc / (Tc.std(1, keepdims=True) + 1e-9)).T / H.shape[1]
    lvl = 10 * np.log10((10 ** (H / 10)).sum(1))[:, None] - 10 * np.log10((10 ** (T / 10)).sum(1))[None, :]
    shape = np.abs(Hc[:, None, :] - Tc[None, :, :]).mean(2)
    length = ends[None, :] - starts[:, None]
    score = corr - 0.05 * shape - 0.1 * np.maximum(0, np.abs(lvl) - 1.0) + 0.05 * length / dur
    score[length < min_loop_s] = -np.inf
    flat = np.argsort(score, axis=None)[::-1][:top_k]
    best = None
    for rank, k in enumerate(flat):
        i, j = np.unravel_index(int(k), score.shape)
        if not np.isfinite(score[i, j]):
            break
        s_smp = _zero_cross(m, int(starts[i] * SR), int(0.005 * SR))
        e_smp = _zero_cross(m, min(len(m) - 1, int(ends[j] * SR)), int(0.005 * SR))
        # Sustained tones at the same pitch on both sides of the seam cancel in an equal-power cross-fade when
        # their phases oppose (a 15+ dB hole was measured). Nudge the end by up to +-align_ms so the two
        # sides line up, then render the cross-fade exactly as the app does and measure the hole.
        e_smp = _align_end(y, s_smp, e_smp, int(crossfade_s * SR), int(align_ms / 1000 * SR))
        dip = seam_dip_db(y, s_smp, e_smp, int(crossfade_s * SR))
        cand = {'start_s': round(s_smp / SR, 4), 'end_s': round(e_smp / SR, 4), 'start_sample': int(s_smp),
                'end_sample': int(e_smp), 'crossfade_s': crossfade_s, 'seam_corr': round(float(corr[i, j]), 3),
                'seam_shape_db': round(float(shape[i, j]), 2), 'seam_level_db': round(float(lvl[i, j]), 2),
                'seam_dip_db': round(dip, 2), 'seam_rank': rank}
        if best is None or dip < best['seam_dip_db'] - 1e-9:
            best = cand
        if dip <= max_dip_db:
            return cand          # the best-scoring loop whose rendered seam has no hole
    return best


def seam_dip_db(y: np.ndarray, s: int, e: int, cf: int, win_s: float = 0.2) -> float:
    """Worst level hole (dB, per channel, 200 ms windows) of the app's equal-power cross-fade of y[e-cf:e] into
    y[s:s+cf], against the level two unrelated sounds would give. ~0 = fine; > 3 dB is an audible dip."""
    if s < 0 or e > len(y) or e - cf < 0 or s + cf > len(y) or cf <= 0:
        return 99.0
    t = np.linspace(0.0, np.pi / 2, cf, dtype=np.float32)[:, None]
    a, b = y[e - cf:e].astype(np.float32), y[s:s + cf].astype(np.float32)
    ga, gb = np.cos(t), np.sin(t)
    x = a * ga + b * gb
    w = max(1, int(win_s * SR))
    n = cf // w
    if n == 0:
        return 0.0
    def pw(z):
        return (z[:n * w].astype(np.float64) ** 2).reshape(n, w, -1).mean(axis=1)
    expect = pw(a * ga) + pw(b * gb)
    got = pw(x)
    loud = expect > expect.max() * 1e-3       # ignore windows that are near silence anyway
    if not loud.any():
        return 0.0
    return float(np.max(10 * np.log10(expect[loud] / (got[loud] + 1e-20))))


def _align_end(y: np.ndarray, s: int, e: int, cf: int, radius: int) -> int:
    """The end point within +-radius samples whose last cf samples best match (in phase) y[s:s+cf]."""
    lo, hi = max(cf, e - radius), min(len(y), e + radius)
    if hi <= lo or s + cf > len(y):
        return e
    m = y.mean(axis=1).astype(np.float64)
    b = m[s:s + cf]
    seg = m[lo - cf:hi]
    c = sps.fftconvolve(seg, b[::-1], mode='valid')          # c[k] = <m[lo-cf+k : lo+k], b>
    return int(lo + int(np.argmax(c)))


def evaluate(meas: dict, loop: dict | None, clap: dict | None, g: dict, pulse: str, mood: str = '',
             notes: bool = False) -> list[str]:
    """Reasons to reject (empty list = keep). mood (when given) lets a dark-allowed mood (DARK_OK) skip the
    'too dark' check of the calm and rhythmic profiles. notes: the brief asks for separate notes (a sparse
    piano), so its onsets are held to the slow-pulse hit limit."""
    r = []
    if meas['raw_lufs'] < g['min_raw_lufs']:
        r.append(f'almost silent ({meas["raw_lufs"]:.1f} LUFS raw)')
    if meas['clip_runs'] > g['max_clip_runs']:
        r.append(f'clipped ({meas["clip_runs"]} flat-top runs)')
    if meas['seconds'] < g['min_seconds']:
        r.append(f'too short after trimming ({meas["seconds"]:.1f} s < {g["min_seconds"]:.0f})')
    if not (g['min_lufs'] <= meas['lufs'] <= g['max_lufs']):
        r.append(f'loudness {meas["lufs"]:.1f} LUFS outside {g["min_lufs"]}..{g["max_lufs"]}')
    if meas['true_peak_db'] > g['max_true_peak_db'] + 0.05:
        r.append(f'true peak {meas["true_peak_db"]:.2f} dBTP')
    hits_max = (g.get('max_transients_slow', g['max_transients_per_min']) if pulse == 'slow' or notes
                else g['max_transients_per_min'])
    if meas['transients_per_min'] > hits_max:
        r.append(f'drum-like hits {meas["transients_per_min"]:.1f}/min > {hits_max}')
    if meas['centroid_hz_median'] > g['max_centroid_hz']:
        r.append(f'too bright (centroid {meas["centroid_hz_median"]:.0f} Hz > {g["max_centroid_hz"]:.0f})')
    if meas['rel_80_500_db'] < g['min_low_band_db']:
        r.append(f'thin low end (80-500 Hz {meas["rel_80_500_db"]:.1f} dB < {g["min_low_band_db"]})')
    if meas['hp200_drop_db'] > g['max_hp200_drop_db']:
        r.append(f'phone check: {meas["hp200_drop_db"]:.1f} dB quieter after a 200 Hz high-pass')
    beat_max = g['max_beat_slow'] if pulse == 'slow' else g['max_beat_none']
    if meas['beat_autocorr'] > beat_max:
        r.append(f'steady beat (pulse {meas["beat_autocorr"]:.2f} > {beat_max} at {meas["beat_period_s"]} s)')
    if meas['longest_dropout_s'] > g['max_dropout_s']:
        r.append(f'silence gap {meas["longest_dropout_s"]:.2f} s')
    if meas.get('longest_quiet_s', 0.0) > g['max_quiet_s']:
        r.append(f'the music all but stops for {meas["longest_quiet_s"]:.1f} s (over 15 dB down)')
    if loop is None:
        r.append('no loop point (bed too short)')
    else:
        if loop['seam_corr'] < g['min_seam_corr']:
            r.append(f'loop seam correlation {loop["seam_corr"]:.2f} < {g["min_seam_corr"]}')
        if abs(loop['seam_level_db']) > g['max_seam_level_db']:
            r.append(f'loop seam level jump {loop["seam_level_db"]:.1f} dB')
        if loop['seam_shape_db'] > g['max_seam_shape_db']:
            r.append(f'loop seam timbre jump {loop["seam_shape_db"]:.1f} dB')
        if loop.get('seam_dip_db', 0.0) > g['max_seam_dip_db']:
            r.append(f'loop seam cancels itself ({loop["seam_dip_db"]:.1f} dB hole in the cross-fade)')
    if clap is not None:
        if clap['p_voice_max_window'] > g['clap_max_voice']:
            r.append(f'CLAP hears voice ({clap["p_voice_max_window"]:.2f} in one window)')
        if clap['margin'] < g['clap_min_margin']:
            r.append(f'CLAP prefers "{clap["best_negative"]}" ({clap["p_best_negative"]:.2f} vs brief {clap["p_positive"]:.2f})')
        if clap['fit_cosine'] < g['clap_min_fit']:
            r.append(f'CLAP fit {clap["fit_cosine"]:.2f} < {g["clap_min_fit"]}')
        dark, low = clap.get('dark_mean'), clap.get('dark_min_window')
        if dark is not None:
            if dark < g.get('clap_min_dark', 0.0):
                r.append(f'not dark enough (CLAP dark/ominous {dark:.2f} < {g["clap_min_dark"]}, hears '
                         f'"{clap.get("top_mood_label")}")')
            elif low is not None and low < g.get('clap_min_dark_window', 0.0):
                r.append(f'a 10 s stretch is not dark (CLAP dark/ominous {low:.2f} < {g["clap_min_dark_window"]})')
            if dark > g.get('clap_max_dark', 1.0) and mood not in DARK_OK:
                r.append(f'sounds like horror (CLAP dark/ominous {dark:.2f} > {g["clap_max_dark"]})')
    return r


# --------------------------------------------------------------------------------------------------
# CLAP (CPU only)
# --------------------------------------------------------------------------------------------------
CLAP_WIN_S, CLAP_HOP_S = 10.0, 5.0
MIN_LOOP_S = 65.0        # the stored loop is 4 s shorter (the cross-fade); musicbank wants 60 s for a long video
MIN_CUT_S = 80.0


def clean_stretch(clap: dict, g: dict) -> tuple[float, float] | None:
    """The longest stretch (start_s, end_s) of a bed in which every CLAP window is free of voice and dark enough.
    The model sometimes sings or turns sweet for ten seconds in an otherwise good bed (pilot 2: most rejected
    suspense and cold beds had one or two such spots), so the bed is cut to its clean part instead of loosening
    the gate. None when there is nothing to cut or less than MIN_CUT_S is left."""
    voice, dark = clap.get('voice_by_window') or [], clap.get('dark_by_window') or []
    good = [v <= g['clap_max_voice'] and d >= g.get('clap_min_dark_window', 0.0) for v, d in zip(voice, dark)]
    if not good or all(good):
        return None
    best, start = (0, 0), None
    for i, ok in enumerate(good + [False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            best, start = max(best, (i - start, start), key=lambda run: run[0]), None
    count, first = best
    seconds = (count - 1) * CLAP_HOP_S + CLAP_WIN_S if count else 0.0
    return (first * CLAP_HOP_S, first * CLAP_HOP_S + seconds) if seconds >= MIN_CUT_S else None


class ClapScorer:
    def __init__(self, model_dir: Path = CLAP_DIR, negatives=NEGATIVES, voice=VOICE_LABELS, threads: int | None = None):
        self.model_dir, self.negatives, self.voice = Path(model_dir), tuple(negatives), tuple(voice)
        self.threads = threads or max(1, (os.cpu_count() or 4) - 2)
        self._model = self._proc = None
        self._text: dict[str, object] = {}
        self._lock = threading.Lock()

    def _load(self):
        import torch
        from transformers import ClapModel, ClapProcessor
        torch.set_num_threads(self.threads)
        t0 = time.monotonic()
        self._model = ClapModel.from_pretrained(str(self.model_dir)).eval().to('cpu')
        self._proc = ClapProcessor.from_pretrained(str(self.model_dir))
        log.info('CLAP loaded on CPU in %.1f s', time.monotonic() - t0)

    def _text_emb(self, labels):
        import torch
        missing = [lab for lab in labels if lab not in self._text]
        if missing:
            ti = self._proc(text=missing, return_tensors='pt', padding=True)
            te = self._model.get_text_features(**ti)
            te = te / te.norm(dim=-1, keepdim=True)
            for lab, e in zip(missing, te):
                self._text[lab] = e
        return torch.stack([self._text[lab] for lab in labels])

    def score(self, x: np.ndarray, positive: str, negatives=None) -> dict:
        """CLAP scores of a bed (mono, 10 s windows every 5 s): the brief's text against the negatives (default: this
        scorer's), the voice group, and the dark/ominous share (DARK_LABELS vs BRIGHT_LABELS, its own softmax)."""
        import torch
        negatives = tuple(negatives) if negatives is not None else self.negatives
        with self._lock, torch.no_grad():
            if self._model is None:
                self._load()
            m = x.mean(axis=1).astype(np.float32) if x.ndim == 2 else x.astype(np.float32)
            win = SR * 10
            hop = int(SR * CLAP_HOP_S)       # windows overlap by half, so a short vocal cannot hide on a border
            chunks = [m[i:i + win] for i in range(0, max(1, len(m) - win + 1), hop)] or [m]
            labels = [positive] + [n for n in negatives if n != positive]
            te = self._text_emb(labels)
            embs = []
            for i in range(0, len(chunks), 8):
                try:
                    ai = self._proc(audio=chunks[i:i + 8], sampling_rate=SR, return_tensors='pt')
                except TypeError:
                    ai = self._proc(audios=chunks[i:i + 8], sampling_rate=SR, return_tensors='pt')
                ae = self._model.get_audio_features(**ai)
                embs.append(ae / ae.norm(dim=-1, keepdim=True))
            ae = torch.cat(embs)
            cos = ae @ te.T
            probs = (cos * self._model.logit_scale_a.exp()).softmax(dim=-1)
            mean_p, mean_cos = probs.mean(0).tolist(), cos.mean(0).tolist()
            vi = [labels.index(v) for v in self.voice if v in labels]
            voice = probs[:, vi].sum(-1) if vi else torch.zeros(len(chunks))
            nj = max(range(1, len(labels)), key=lambda j: mean_p[j])
            mood_labels = list(DARK_LABELS + BRIGHT_LABELS)
            dp = ((ae @ self._text_emb(mood_labels).T) * self._model.logit_scale_a.exp()).softmax(dim=-1)
            dark = dp[:, :len(DARK_LABELS)].sum(-1)
            mood_mean = dp.mean(0).tolist()
            return {
                'positive_text': positive, 'windows': len(chunks),
                'fit_cosine': round(mean_cos[0], 4), 'p_positive': round(mean_p[0], 4),
                'p_positive_min_window': round(float(probs[:, 0].min()), 4),
                'p_by_label': {lab: round(p, 4) for lab, p in zip(labels[1:], mean_p[1:])},
                'p_voice_max_window': round(float(voice.max()), 4),
                'best_negative': labels[nj], 'p_best_negative': round(mean_p[nj], 4),
                'margin': round(mean_p[0] - mean_p[nj], 4),
                'dark_mean': round(float(dark.mean()), 4), 'dark_min_window': round(float(dark.min()), 4),
                'top_mood_label': mood_labels[max(range(len(mood_labels)), key=lambda j: mood_mean[j])],
                'p_by_mood_label': {lab: round(p, 4) for lab, p in zip(mood_labels, mood_mean)},
                'voice_by_window': [round(v, 3) for v in voice.tolist()],
                'dark_by_window': [round(v, 3) for v in dark.tolist()],
            }


# --------------------------------------------------------------------------------------------------
# GPU courtesy, stop rules, locks, atomic files
# --------------------------------------------------------------------------------------------------
def read_smi() -> tuple[int, int]:
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f'nvidia-smi failed ({out.returncode}): {out.stderr.strip()[:200]}')
    used, total = (int(v) for v in out.stdout.strip().splitlines()[0].split(','))
    return used, total


class GpuGuard:
    """Waits while someone else uses the GPU. WDDM hides per-process memory, so 'others' is the total used
    minus what this process holds; a ~300 MiB desktop/driver baseline is allowed on top of the limit."""

    def __init__(self, others_mib=1536, baseline_mib=300, need_mib=6200, poll_s=30.0, max_wait_s=30 * 60.0,
                 smi=read_smi, sleep=time.sleep, clock=time.monotonic):
        self.others_mib, self.baseline_mib, self.need_mib = others_mib, baseline_mib, need_mib
        self.poll_s, self.max_wait_s, self.smi, self.sleep, self.clock = poll_s, max_wait_s, smi, sleep, clock

    def check(self, own_mib: int) -> tuple[bool, str]:
        used, total = self.smi()
        others = max(0, used - own_mib)
        if others > self.others_mib + self.baseline_mib:
            return False, f'another process holds about {others} MiB (limit {self.others_mib}+{self.baseline_mib})'
        if total - others < self.need_mib:
            return False, f'only {total - others} MiB could be ours, need {self.need_mib}'
        return True, f'{used}/{total} MiB used, {own_mib} ours'

    def wait(self, own_fn, stop_fn, on_busy=None) -> str:
        """'ok' when free, 'timeout' after max_wait_s, 'stop' if stop_fn() says so, 'error' without nvidia-smi."""
        t0, released, waited = self.clock(), False, False
        while True:
            try:
                ok, why = self.check(int(own_fn()))
            except Exception as e:  # noqa: BLE001
                log.error('GPU check failed: %s', e)
                return 'error'
            if ok:
                if waited:
                    log.info('GPU free again (%s)', why)
                return 'ok'
            if on_busy and not released:
                on_busy()            # free our own VRAM while we wait
                released = True
            waited = True
            if self.clock() - t0 >= self.max_wait_s:
                log.warning('GPU still busy after %.0f min (%s); stopping, run again later', self.max_wait_s / 60, why)
                return 'timeout'
            reason = stop_fn()
            if reason:
                log.info('stopping while waiting for the GPU: %s', reason)
                return 'stop'
            log.info('GPU busy: %s; checking again in %.0f s', why, self.poll_s)
            self.sleep(min(self.poll_s, max(1.0, self.max_wait_s - (self.clock() - t0))))


def next_deadline(hhmm: str, now: dt.datetime) -> dt.datetime:
    h, m = (int(v) for v in hhmm.split(':'))
    d = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return d if d > now else d + dt.timedelta(days=1)


class Stopper:
    def __init__(self, bank: Path, stop_at: str | None = None, max_minutes: float | None = None, now=dt.datetime.now):
        self.now = now
        self.deadline = next_deadline(stop_at, now()) if stop_at else None
        self.end = time.monotonic() + max_minutes * 60 if max_minutes else None
        self.stop_file = Path(bank) / 'STOP'
        self.interrupted = False

    def reason(self, need_s: float = 0.0) -> str | None:
        if self.interrupted:
            return 'interrupted'
        if self.stop_file.exists():
            return f'{self.stop_file.name} file present'
        if self.deadline and self.now() + dt.timedelta(seconds=need_s) >= self.deadline:
            return f'stop time {self.deadline:%Y-%m-%d %H:%M}'
        if self.end and time.monotonic() + need_s >= self.end:
            return 'max minutes reached'
        return None


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == 'nt':   # never os.kill(pid, 0) on Windows: it terminates the process
        import ctypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5     # access denied: it exists
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259                    # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class FileLock:
    def __init__(self, path: Path, stale_s: float | None = None, timeout_s: float = 0.0, poll_s: float = 0.2):
        self.path, self.stale_s, self.timeout_s, self.poll_s, self.held = Path(path), stale_s, timeout_s, poll_s, False

    def _stale(self) -> bool:
        try:
            info = json.loads(self.path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return True
        except Exception:  # noqa: BLE001  (half-written by another process?)
            try:
                return time.time() - self.path.stat().st_mtime > 30
            except FileNotFoundError:
                return True
        if not pid_alive(int(info.get('pid', -1))):
            return True
        return bool(self.stale_s and time.time() - float(info.get('time', 0)) > self.stale_s)

    def acquire(self) -> bool:
        deadline = time.monotonic() + self.timeout_s
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                    json.dump({'pid': os.getpid(), 'time': time.time()}, fh)
                self.held = True
                return True
            except FileExistsError:
                if self._stale():
                    try:
                        os.remove(self.path)
                    except (FileNotFoundError, PermissionError):
                        pass
                    continue
                if time.monotonic() >= deadline:
                    return False
                time.sleep(self.poll_s)

    def release(self):
        if self.held:
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass
            self.held = False

    def __enter__(self):
        if not self.acquire():
            raise TimeoutError(f'could not take {self.path}')
        return self

    def __exit__(self, *exc):
        self.release()


def write_json_atomic(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(data, fh, indent=1, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        for i in range(30):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:      # a reader has it open on Windows; try again shortly
                time.sleep(0.1 * (i + 1))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(4 * MIB), b''):
            h.update(block)
    return h.hexdigest()


def read_index(path: Path) -> dict:
    if not Path(path).exists():
        return {'version': 1, 'beds': []}
    data = json.loads(Path(path).read_text(encoding='utf-8'))   # corrupt -> raise, never overwrite it
    if not isinstance(data, dict) or not isinstance(data.get('beds'), list):
        raise ValueError(f'{path} is not a bank index (no "beds" list); not touching it')
    return data


def add_to_index(bank: Path, entries: list[dict]) -> dict:
    """Merge entries into index.json under the index lock. Existing ids keep their status and app keys."""
    bank = Path(bank)
    with FileLock(bank / 'index.lock', stale_s=120, timeout_s=60):
        idx = read_index(bank / 'index.json')
        pos = {b.get('id'): i for i, b in enumerate(idx['beds'])}
        for e in entries:
            if e['id'] in pos:
                old = idx['beds'][pos[e['id']]]
                merged = {**old, **e}
                merged['status'] = old.get('status', e.get('status', 'unused'))
                idx['beds'][pos[e['id']]] = merged
            else:
                pos[e['id']] = len(idx['beds'])
                idx['beds'].append(e)
        idx.update({
            'version': idx.get('version', 1),
            'updated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
            'about': 'Music bank built by tools/music_bank_build.py. status: unused | reserved:<run> | used:<run> | claimed.',
            'loop_convention': ('play to loop.end_s; over the last crossfade_s before it, equal-power cross-fade into '
                                '[start_s, start_s+crossfade_s], then continue from start_s+crossfade_s'),
        })
        write_json_atomic(bank / 'index.json', idx)
        return idx


class State:
    def __init__(self, path: Path):
        self.path, self._lock = Path(path), threading.Lock()
        self.data = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'version': 1, 'briefs': {}}

    def cand(self, bid: str, sig: str, seed: int) -> dict | None:
        b = self.data['briefs'].get(bid)
        return b['candidates'].get(str(seed)) if b and b.get('sig') == sig else None

    def record(self, bid: str, sig: str, seed: int, rec: dict) -> None:
        with self._lock:
            b = self.data['briefs'].get(bid)
            if not b or b.get('sig') != sig:
                b = self.data['briefs'][bid] = {'sig': sig, 'candidates': {}}
            b['candidates'][str(seed)] = rec
            b['updated'] = dt.datetime.now().astimezone().isoformat(timespec='seconds')
            write_json_atomic(self.path, self.data)


# --------------------------------------------------------------------------------------------------
# ACE-Step 1.5 generator (GPU)
# --------------------------------------------------------------------------------------------------
def model_info(config_path: str, steps: int, guidance: float | None, offload: bool) -> dict:
    info = {'name': 'ACE-Step 1.5', 'config': config_path, 'inference_steps': steps, 'guidance_scale': guidance,
            'cpu_offload': offload, 'lm_planner': False, 'weights_source': 'huggingface.co/ACE-Step/Ace-Step1.5'}
    meta = ACE_DIR / '.cache' / 'huggingface' / 'download' / config_path / 'model.safetensors.metadata'
    try:
        lines = meta.read_text(encoding='utf-8').splitlines()
        info['weights_revision'], info['weights_sha256'] = lines[0].strip(), lines[1].strip()
        info['weights_hash_source'] = 'Hugging Face download etag (sha256 of model.safetensors)'
    except (OSError, IndexError):
        info['weights_sha256'] = None
    try:
        out = subprocess.run(['git', '-C', str(ACE_SRC), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                             text=True, timeout=20)
        info['code_commit'] = out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        info['code_commit'] = None
    return info


class AceGenerator:
    def __init__(self, config_path='acestep-v15-turbo', steps=8, guidance=None, offload=True, use_bpm=True,
                 log_dir: Path | None = None):
        self.config_path, self.steps, self.guidance, self.offload, self.use_bpm = config_path, steps, guidance, offload, use_bpm
        self.log_dir, self.h, self.ctx_mib, self.cuda_on = log_dir, None, 0, False

    @property
    def loaded(self) -> bool:
        return self.h is not None

    def own_mib(self) -> int:
        if not self.cuda_on:
            return 0
        import torch
        try:
            return int(torch.cuda.memory_reserved() / MIB) + self.ctx_mib
        except Exception:  # noqa: BLE001  (a CUDA error after an out-of-memory: count the context only)
            return self.ctx_mib

    def load(self):
        os.environ['ACESTEP_CHECKPOINTS_DIR'] = str(ACE_DIR)
        os.environ['HF_HUB_OFFLINE'] = '1'            # never download silently from here
        os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
        import torch
        if not self.cuda_on:
            u0 = read_smi()[0]
            torch.zeros(1, device='cuda')
            torch.cuda.synchronize()
            self.cuda_on = True
            self.ctx_mib = int(min(800, max(250, read_smi()[0] - u0 - torch.cuda.memory_reserved() / MIB)))
        if self.log_dir:
            try:
                from loguru import logger as ace_log
                ace_log.remove()
                ace_log.add(str(Path(self.log_dir) / 'acestep.log'), level='INFO', rotation='20 MB')
            except Exception:  # noqa: BLE001
                pass
        import acestep.core.generation.handler.init_service_downloads as isd
        from acestep.model_downloader import _contains_model_weights
        need = (self.config_path, 'vae', 'Qwen3-Embedding-0.6B')
        # upstream also wants the 1.7B planner (left out on purpose) and would download 3.8 GB without this
        isd.check_main_model_exists = lambda p=None: all(_contains_model_weights(ACE_DIR / c) for c in need)
        from acestep.handler import AceStepHandler
        t0 = time.monotonic()
        h = AceStepHandler()
        msg, ok = h.initialize_service(project_root=str(ACE_SRC), config_path=self.config_path, device='cuda',
                                       offload_to_cpu=self.offload, use_flash_attention=False)
        if not ok:
            raise RuntimeError(f'ACE-Step init failed: {msg}')
        self.h = h
        log.info('ACE-Step %s loaded in %.1f s (offload %s, CUDA context ~%d MiB)', self.config_path,
                 time.monotonic() - t0, self.offload, self.ctx_mib)

    def release(self):
        if self.h is None:
            return
        import torch
        self.h = None
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001  (after an out-of-memory the cache may refuse; the process exits soon)
            log.warning('could not empty the CUDA cache: %s', str(e).splitlines()[0])
        log.info('released the model to free VRAM (%d MiB still held by this process)', self.own_mib())

    def generate(self, brief: dict, seed: int, seconds: float) -> tuple[np.ndarray, dict]:
        import torch
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        bpm = int(brief['tempo']) if self.use_bpm and brief.get('tempo') else None
        p = GenerationParams(task_type='text2music', caption=brief['caption'], lyrics=LYRICS, instrumental=True,
                             vocal_language='unknown', bpm=bpm, keyscale=brief.get('key', ''), duration=float(seconds),
                             inference_steps=self.steps, seed=int(seed), thinking=False, use_cot_metas=False,
                             use_cot_caption=False, use_cot_language=False, enable_normalization=False)
        if self.guidance is not None:
            p.guidance_scale = float(self.guidance)
        cfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[int(seed)], audio_format='flac')
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        res = generate_music(self.h, None, params=p, config=cfg, save_dir=None)
        gen_s = time.monotonic() - t0
        if not res.success or not res.audios or res.audios[0].get('tensor') is None:
            raise RuntimeError(f'generation failed: {res.error or res.status_message}')
        a = res.audios[0]
        x = a['tensor'].detach().float().cpu().numpy().T
        sr = int(a.get('sample_rate') or SR)
        if sr != SR:
            x = sps.resample_poly(x, SR, sr, axis=0).astype(np.float32)
        info = {'generate_s': round(gen_s, 1), 'peak_reserved_mib': int(torch.cuda.max_memory_reserved() / MIB),
                'peak_alloc_mib': int(torch.cuda.max_memory_allocated() / MIB)}
        del res, a
        torch.cuda.empty_cache()
        return as_stereo(x), info


# --------------------------------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------------------------------
def write_flac(path: Path, y: np.ndarray, seed: int) -> None:
    import soundfile as sf
    rng = np.random.default_rng(seed)
    d = (rng.random(y.shape, dtype=np.float32) - rng.random(y.shape, dtype=np.float32)) / 32768.0   # TPDF dither
    q = np.clip(y + d, -1.0, 32767 / 32768)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    sf.write(str(tmp), q, SR, format='FLAC', subtype='PCM_16')
    os.replace(tmp, path)


def bake_loop(y: np.ndarray, loop: dict) -> np.ndarray:
    """The loop [start, end) as a file that repeats seamlessly from its first sample to its last: the last
    crossfade_s before the end are cross-faded (equal power, as the app does) into the start, so the file's end
    runs straight on into its beginning. The app then plays the whole file as a loop (loop_point None), even
    where only a path reaches the mixer; the intro before the loop start is dropped (cue changes cross-fade)."""
    s, e = int(loop['start_sample']), int(loop['end_sample'])
    cf = int(round(float(loop['crossfade_s']) * SR))
    if cf <= 0 or e - cf <= s + cf or e > len(y):
        return y[s:e].copy()
    t = np.linspace(0.0, np.pi / 2, cf, dtype=np.float32)[:, None]
    out = y[s:e - cf].copy()
    out[:cf] = y[e - cf:e] * np.cos(t) + y[s:s + cf] * np.sin(t)
    return out


def build_order(briefs: list[dict], state: 'State', candidates: int, retry_errors: bool = False) -> list:
    """Candidates (brief, sig, seed) not made yet, in build order: priority 0 (fear) before the rest, and inside a
    priority the moods take turns (round robin), so a night cut short still leaves every mood some stock."""
    per: dict[tuple[int, str], list] = {}
    for b in briefs:
        sig = brief_sig(b)
        for turn, seed in enumerate(brief_seeds(b, int(b.get('candidates') or candidates))):
            rec = state.cand(b['id'], sig, seed)
            if rec is None or (retry_errors and rec.get('result') == 'error'):
                per.setdefault((int(b.get('priority', 0) or 0), b['mood']), []).append((turn, b, sig, seed))
    # Every brief's third try before any brief's fourth: twenty minutes gave nine tracks for the sea and none for a house.
    per = {key: [row[1:] for row in sorted(rows, key=lambda row: (row[0], hashlib.md5(row[1]['id'].encode()).hexdigest()))] for key, rows in per.items()}
    out = []
    for level in sorted({key[0] for key in per}):
        queues = [per[key] for key in per if key[0] == level]
        for turn in range(max(len(q) for q in queues)):
            out.extend(q[turn] for q in queues if turn < len(q))
    return out


def _oom(error: BaseException) -> bool:
    return 'out of memory' in str(error).lower()


HUNG = 5   # run_watched: the child made no progress for too long and was killed


def _stamp(path: Path) -> tuple[int, int]:
    try:
        st = os.stat(path)
        return st.st_size, st.st_mtime_ns
    except OSError:
        return 0, 0


def run_watched(cmd: list, watch: Path, hang_s: float, poll_s: float = 15.0, popen=subprocess.Popen,
                clock=time.monotonic, sleep=time.sleep) -> int:
    """Run one builder child and return its exit code. The child writes a line to its log (watch) at least
    once a minute (per candidate, per check, per GPU poll). When the log has not changed for hang_s seconds
    the child is stuck (seen in the pilot: another job took the GPU mid-candidate and the CUDA call never
    came back, 0 % GPU use for minutes): it is killed and HUNG is returned, so the overnight loop starts a
    fresh one. Its candidate was not recorded, so it is made again."""
    proc = popen(cmd)
    mark, since = _stamp(watch), clock()
    while True:
        code = proc.poll()
        if code is not None:
            return int(code)
        sleep(poll_s)
        now = _stamp(watch)
        if now != mark:
            mark, since = now, clock()
        elif clock() - since >= hang_s:
            log.warning('overnight: no progress in %s for %.0f min; the builder is stuck, killing it', Path(watch).name,
                        hang_s / 60)
            try:
                proc.kill()
                proc.wait(timeout=60)
            except Exception as e:  # noqa: BLE001
                log.error('overnight: could not kill the stuck builder: %s', e)
            return HUNG


def overnight(run_child, stopper: 'Stopper', sleep=time.sleep, pause_s: float = 60.0, max_failures: int = 5,
              max_hangs: int = 6) -> int:
    """Run the builder (run_child() -> exit code, a fresh process each time) until it finishes (0), is stopped
    (2: stop time, STOP file) or another builder holds the lock (4). A busy or taken GPU (3) is waited out and
    tried again after pause_s; a stuck child that was killed (HUNG) too, up to max_hangs in a row; a crash (1)
    up to max_failures in a row. Returns the last useful exit code."""
    failures = hangs = 0
    while True:
        why = stopper.reason()
        if why:
            log.info('overnight: stopping (%s)', why)
            return 2
        code = run_child()
        if code in (0, 2, 4):
            log.info('overnight: builder exited %d; done', code)
            return code
        hangs = hangs + 1 if code == HUNG else 0
        failures = failures + 1 if code not in (3, HUNG) else 0
        if failures >= max_failures or hangs >= max_hangs:
            log.error('overnight: the builder %s %d times in a row; stopping (see logs/build.log)',
                      'got stuck' if hangs >= max_hangs else 'failed', max(failures, hangs))
            return 1
        log.info('overnight: builder exited %d (%s); starting it again in %.0f s', code,
                 {3: 'GPU busy or taken', HUNG: 'stuck, killed'}.get(code, 'error'), pause_s)
        sleep(pause_s)


BED_LOUDNESS = -18.2   # the app's bed level (longedit.BED_LOUDNESS, the synthesized beds): stored beds sit there


class Builder:
    def __init__(self, bank: Path, briefs: list[dict], gen, scorer, guard: GpuGuard, stopper: Stopper, *,
                 candidates=2, seconds=150.0, gates=None, target_lufs=BED_LOUDNESS, tp_ceiling=-1.0, keep_rejects=10,
                 retry_errors=False, model=None):
        self.bank, self.briefs, self.gen, self.scorer, self.guard, self.stopper = Path(bank), briefs, gen, scorer, guard, stopper
        self.candidates, self.seconds, self.gates = candidates, seconds, gates or GATES
        self.target_lufs, self.tp_ceiling, self.keep_rejects, self.retry_errors = target_lufs, tp_ceiling, keep_rejects, retry_errors
        self.model = model or {}
        self.state = State(self.bank / 'build_state.json')
        self.logs = self.bank / 'logs'
        self.logs.mkdir(parents=True, exist_ok=True)
        ignore = self.bank / '.gitignore'     # GBs of audio: keep the whole bank out of git
        if not ignore.exists():
            ignore.write_text('# made by tools/music_bank_build.py: generated audio bank (GBs), not for git\n*\n',
                              encoding='utf-8')
        self.kept: list[dict] = []
        self.counts: dict[str, dict[str, int]] = {}
        rej = self.bank / '_rejects'
        self.rejects_kept = sum(1 for _ in rej.rglob('*.flac')) if rej.exists() else 0

    def todo(self) -> list[tuple[dict, str, int]]:
        return build_order(self.briefs, self.state, self.candidates, self.retry_errors)

    def _count(self, mood: str, result: str):
        self.counts.setdefault(mood, {}).setdefault(result, 0)
        self.counts[mood][result] += 1

    def process(self, b: dict, sig: str, seed: int, x_raw: np.ndarray, ginfo: dict) -> dict:
        """Check one candidate; keep it (FLAC + index) or log it as rejected. Returns the state record."""
        t0 = time.monotonic()
        x_raw = as_stereo(x_raw)
        fam = family(b)
        g = self.gates.get(fam, GATES.get(fam, GATES['fear']))
        bid = bed_id(b, sig, seed)
        meas = {'raw_seconds': round(len(x_raw) / SR, 2), 'raw_peak': round(float(np.abs(x_raw).max()), 4),
                'raw_lufs': round(loudness_lufs(x_raw), 2), 'clip_runs': clip_runs(x_raw)}
        y, tinfo = trim(x_raw)
        meas.update(tinfo)
        loop = clap = None
        if len(y) < SR * 5:
            meas.update(seconds=round(len(y) / SR, 2), lufs=-99.0, true_peak_db=-99.0)
            reasons = ['almost nothing left after trimming silence']
        else:
            y, shelf = rebalance(y, g['max_hp200_drop_db'] - 2.0, g['max_hp200_drop_db'] - 4.0)
            y, lift = ride(y)
            y, gain = normalise(y, self.target_lufs, self.tp_ceiling)
            meas.update(dip_lift_db=lift, seconds=round(len(y) / SR, 2), low_shelf_cut_db=shelf, gain_db=round(gain, 2), lufs=round(loudness_lufs(y), 2),
                        true_peak_db=round(true_peak_db(y), 2))
            labels = NEGATIVES_BY_PROFILE.get(fam, NEGATIVES)
            clap = self.scorer.score(y, b['clap_text'], labels)
            part = clean_stretch(clap, g)
            if part:
                y = y[int(part[0] * SR):int(part[1] * SR)].copy()
                _fade(y, 0.02, 0.05)
                y, gain2 = normalise(y, self.target_lufs, self.tp_ceiling)
                clap = self.scorer.score(y, b['clap_text'], labels)      # judged again, on what is kept
                g = {**g, 'min_seconds': min(g['min_seconds'], MIN_CUT_S - 0.5)}
                meas.update(cut_to_s=[round(v, 1) for v in part], seconds=round(len(y) / SR, 2),
                            gain_db=round(gain + gain2, 2), lufs=round(loudness_lufs(y), 2),
                            true_peak_db=round(true_peak_db(y), 2))
            meas.update(analyse(y))
            loop = find_loop(y, min_loop_s=MIN_LOOP_S)
            reasons = evaluate(meas, loop, clap, g, b.get('pulse', 'none'), b['mood'],
                               notes=b.get('onsets') == 'notes')
        now = dt.datetime.now().astimezone().isoformat(timespec='seconds')
        rec = {'result': 'rejected' if reasons else 'kept', 'reasons': reasons, 'bed_id': bid, 'time': now,
               'measure': meas, 'loop': loop, 'clap': clap, 'gen': ginfo}
        if not reasons:
            # The stored file IS the loop (bake_loop): it repeats seamlessly from its first sample to its last, so
            # the app loops the whole file (loop_point None) even where only the path reaches the mixer. Then it
            # is brought to the app's bed level again (the cross-fade moves it a little).
            if loop:
                y, gain2 = normalise(bake_loop(y, loop), self.target_lufs, self.tp_ceiling)
                meas.update(seconds=round(len(y) / SR, 2), lufs=round(loudness_lufs(y), 2),
                            true_peak_db=round(true_peak_db(y), 2), gain_db=round(meas.get('gain_db', 0.0) + gain2, 2))
                loop = {**loop, 'baked': True, 'file_is_loop': True, 'source_start_s': loop['start_s'],
                        'source_end_s': loop['end_s']}
            rel = f'{b["mood"]}/{bid}.flac'
            path = self.bank / rel
            write_flac(path, y, seed)
            entry = {
                'id': bid, 'mood': b['mood'], 'family': fam, 'music_family': b.get('music_family') or app_family(b['mood']),
                'file': rel,
                'tags': {k: b.get(k) for k in ('setting', 'palette', 'pulse', 'energy', 'tempo', 'key', 'instruments')},
                'tag_list': b.get('tags', []),
                'seconds': meas['seconds'], 'sample_rate': SR, 'channels': 2, 'lufs': meas['lufs'],
                'true_peak_db': meas['true_peak_db'], 'loop': loop,
                # Field names musicbank.py reads: duration (s), loop_point (None: the whole file is the loop, see
                # bake_loop) and clap (one number, the brief's CLAP probability against the negatives; ties go to
                # the higher). dark is the CLAP dark/ominous share (1 = dark).
                'duration': meas['seconds'], 'loop_point': None,
                'clap': clap['p_positive'] if clap else 0.0, 'dark': clap.get('dark_mean') if clap else None,
                'clap_scores': clap,
                'dsp': {k: meas[k] for k in ('centroid_hz_median', 'rel_80_500_db', 'hp200_drop_db', 'transients_per_min',
                                             'beat_autocorr', 'longest_dropout_s', 'trim_tail_s', 'raw_lufs',
                                             'low_shelf_cut_db', 'longest_quiet_s', 'dip_lift_db')},
                'seed': seed, 'brief_id': b['id'], 'brief_sig': sig, 'prompt': b['caption'], 'lyrics': LYRICS,
                'bpm': b.get('tempo') if getattr(self.gen, 'use_bpm', True) else None, 'key': b.get('key'),
                'model': {**self.model, 'generation': ginfo},
                'licence': LICENCE['outputs'], 'licence_detail': LICENCE,   # musicbank.py wants one line in 'licence'
                'sha256': sha256_file(path), 'status': 'unused', 'created': now,
            }
            add_to_index(self.bank, [entry])
            self.kept.append(entry)
        else:
            with open(self.logs / 'rejects.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(json.dumps({'id': bid, 'brief': b['id'], 'mood': b['mood'], **rec}) + '\n')
            if self.rejects_kept < self.keep_rejects and len(y) >= SR * 5:
                write_flac(self.bank / '_rejects' / b['mood'] / f'{bid}.flac', y, seed)
                (self.bank / '_rejects' / b['mood'] / f'{bid}.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
                self.rejects_kept += 1
        self.state.record(b['id'], sig, seed, rec)
        self._count(b['mood'], rec['result'])
        v = clap or {}
        log.info('%s %s (%.0f s, %.1f LUFS, CLAP brief %.2f vs "%s" %.2f, dark %.2f (min %.2f), voice %.2f, hits %.1f/min, '
                 'centroid %.0f Hz, phone -%.1f dB after a %.1f dB low cut) %s [%.1f s checks]',
                 rec['result'].upper(), bid, meas['seconds'], meas['lufs'], v.get('p_positive', 0), v.get('best_negative', '-'),
                 v.get('p_best_negative', 0), v.get('dark_mean', 0), v.get('dark_min_window', 0),
                 v.get('p_voice_max_window', 0), meas.get('transients_per_min', 0),
                 meas.get('centroid_hz_median', 0), meas.get('hp200_drop_db', 0), meas.get('low_shelf_cut_db', 0),
                 '; '.join(reasons), time.monotonic() - t0)
        return rec

    def _post(self, b, sig, seed, x, ginfo):
        try:
            return self.process(b, sig, seed, x, ginfo)
        except Exception as e:  # noqa: BLE001
            log.exception('checking %s seed %s failed', b['id'], seed)
            rec = {'result': 'error', 'reasons': [f'check failed: {type(e).__name__}: {e}'],
                   'time': dt.datetime.now().astimezone().isoformat(timespec='seconds')}
            try:
                self.state.record(b['id'], sig, seed, rec)
            except Exception:  # noqa: BLE001
                log.exception('could not save state')
            self._count(b['mood'], 'error')
            return rec

    def run(self) -> int:
        todo = self.todo()
        log.info('%d briefs, %d candidates to make (%d per brief, %.0f s each)', len(self.briefs), len(todo),
                 self.candidates, self.seconds)
        if not todo:
            log.info('nothing to do: every brief is done')
            return 0
        code, est, errors, made, started = 0, 90.0, 0, 0, time.monotonic()
        pending: Future | None = None
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                for number, (b, sig, seed) in enumerate(todo, 1):
                    why = self.stopper.reason(need_s=est)
                    if why:
                        log.info('stopping before %s seed %s: %s', b['id'], seed, why)
                        code = 2
                        break
                    w = self.guard.wait(self.gen.own_mib, self.stopper.reason, on_busy=self.gen.release)
                    if w != 'ok':
                        code = {'timeout': 3, 'stop': 2}.get(w, 1)
                        break
                    if not self.gen.loaded:
                        try:
                            self.gen.load()
                        except Exception as e:  # noqa: BLE001
                            if not _oom(e):
                                raise
                            log.warning('another job took the GPU while the model loaded (%s); stopping so a fresh '
                                        'process can try again (--overnight does that by itself)', str(e).splitlines()[0])
                            code = 3
                            break
                    left = (len(todo) - number + 1) * est
                    log.info('[%d/%d] %s seed %s (%s); about %.1f h left for this list', number, len(todo), b['id'],
                             seed, b['mood'], left / 3600)
                    t0 = time.monotonic()
                    try:
                        x, ginfo = self.gen.generate(b, seed, self.seconds)
                        errors = 0
                    except Exception as e:  # noqa: BLE001
                        log.error('generation of %s seed %s failed: %s', b['id'], seed, str(e).splitlines()[0])
                        self.gen.release()
                        if _oom(e):
                            # Another job took the GPU mid-candidate (seen in the pilot). The candidate is not
                            # recorded, so it is made next time; this process stops (its CUDA state may be
                            # broken) and --overnight starts a fresh one once the GPU is free again.
                            log.warning('out of GPU memory: another job is using the GPU; stopping (exit 3), the '
                                        'candidate is made on the next run')
                            code = 3
                            break
                        errors += 1
                        self.state.record(b['id'], sig, seed, {
                            'result': 'error', 'reasons': [f'{type(e).__name__}: {e}'],
                            'time': dt.datetime.now().astimezone().isoformat(timespec='seconds')})
                        self._count(b['mood'], 'error')
                        if errors >= 3:
                            log.error('3 failures in a row; stopping')
                            code = 1
                            break
                        continue
                    if pending is not None:
                        pending.result()
                    pending = pool.submit(self._post, b, sig, seed, x, ginfo)
                    made += 1
                    est = 0.7 * est + 0.3 * (time.monotonic() - t0 + 5)
            except KeyboardInterrupt:
                log.warning('interrupted; finishing the current check and saving state')
                code = 2
            finally:
                if pending is not None:
                    pending.result()
        self.summary(made, time.monotonic() - started)
        return code

    def summary(self, made: int, secs: float):
        per = ', '.join(f'{m}: ' + '/'.join(f'{k} {v}' for k, v in sorted(c.items())) for m, c in sorted(self.counts.items()))
        log.info('this run: %d candidates in %.1f min (%.0f s each); %s', made, secs / 60, secs / max(made, 1), per or '-')
        try:
            idx = read_index(self.bank / 'index.json')
            stock: dict[str, int] = {}
            for e in idx['beds']:
                if e.get('status', 'unused') == 'unused':
                    stock[e['mood']] = stock.get(e['mood'], 0) + 1
            log.info('bank now: %d beds, unused by mood: %s', len(idx['beds']), stock or '-')
        except Exception as e:  # noqa: BLE001
            log.warning('could not read the index for the summary: %s', e)
        if self.kept:
            pick = random.Random(len(self.kept)).sample(self.kept, min(10, len(self.kept)))
            p = self.logs / f'spotcheck-{dt.datetime.now():%Y%m%d-%H%M%S}.txt'
            p.write_text('Listen to these; mark any you dislike as "claimed" in index.json (or delete the entry and file):\n' +
                         ''.join(f'{(self.bank / e["file"]).as_posix()}  [{e["mood"]}, {e["tags"].get("setting")}, '
                                 f'{"+".join(e["tags"].get("palette") or [])}]\n' for e in pick), encoding='utf-8')
            log.info('spot-check list: %s', p)


# --------------------------------------------------------------------------------------------------
# Self-test (no GPU, no ACE-Step; CLAP on CPU only if its weights and the app's beds are present)
# --------------------------------------------------------------------------------------------------
def _fx_drone(seconds=120.0, seed=0, sub_only=False, low_cut=False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    if sub_only:
        parts = [(40, 1.0)]
    elif low_cut:
        parts = [(1200, 0.6), (1800, 0.5), (2400, 0.4)]
    else:
        parts = [(55, 1.0), (110, 0.8), (165, 0.6), (220, 0.6), (330, 0.5), (440, 0.3)]
    out = np.zeros((len(t), 2))
    for ch in range(2):
        s = sum(a * np.sin(2 * np.pi * f * (1 + 0.001 * ch) * t + rng.uniform(0, 6.28)) for f, a in parts)
        s = s * (0.75 + 0.25 * np.sin(2 * np.pi * t / 10 + ch))
        lo, hi = (900, 4000) if low_cut else ((30, 60) if sub_only else (40, 800))
        noise = sps.sosfilt(sps.butter(2, [lo, hi], 'bandpass', fs=SR, output='sos'), rng.standard_normal(len(t)))
        out[:, ch] = s + 0.3 * noise / (np.std(noise) + 1e-9) * 0.3
    return (out / np.abs(out).max() * 0.3).astype(np.float32)


def _fx_drums(seconds=120.0) -> np.ndarray:
    x = _fx_drone(seconds, 1)
    n = int(0.25 * SR)
    tt = np.arange(n) / SR
    kick = (np.sin(2 * np.pi * 60 * tt) * np.exp(-tt * 18)).astype(np.float32)
    for i in range(0, len(x) - n, int(0.5 * SR)):
        x[i:i + n] += 1.2 * kick[:, None]
    return x


def _fx_bright(seconds=120.0) -> np.ndarray:
    rng = np.random.default_rng(3)
    n = rng.standard_normal((int(seconds * SR), 2))
    n = sps.sosfilt(sps.butter(4, 2500, 'highpass', fs=SR, output='sos'), n, axis=0)
    return (0.1 * n / np.abs(n).max() + 0.02 * _fx_drone(seconds, 3)).astype(np.float32)


def _fx_periodic(seconds=130.0, period=40.0):
    rng = np.random.default_rng(5)
    t = np.arange(int(seconds * SR)) / SR
    lowp = sps.sosfilt(sps.butter(4, 300, 'lowpass', fs=SR, output='sos'), rng.standard_normal(len(t)))
    high = sps.sosfilt(sps.butter(4, 3000, 'highpass', fs=SR, output='sos'), rng.standard_normal(len(t)))

    def mix(tt):
        return 0.5 + 0.5 * np.sin(2 * np.pi * np.asarray(tt) / period)
    a = mix(t)
    s = a * lowp / np.std(lowp) + (1 - a) * high / np.std(high)
    return as_stereo((0.05 * s).astype(np.float32)), mix


class _FakeGen:
    use_bpm = True

    def __init__(self):
        self.loaded, self.calls = False, 0

    def own_mib(self):
        return 0

    def load(self):
        self.loaded = True

    def release(self):
        pass

    def generate(self, brief, seed, seconds):
        self.calls += 1
        x = _fx_drone(110.0, seed % 1000)
        n = int(4 * SR)
        x = np.concatenate([x, x[:n] * np.linspace(1, 0, n, dtype=np.float32)[:, None], np.zeros((6 * SR, 2), np.float32)])
        return x, {'generate_s': 0.0}


class _FakeScorer:
    def score(self, x, positive, negatives=None):
        return {'positive_text': positive, 'windows': 1, 'fit_cosine': 0.5, 'p_positive': 0.9, 'p_positive_min_window': 0.9,
                'p_by_label': {}, 'p_voice_max_window': 0.01, 'best_negative': 'drums', 'p_best_negative': 0.02, 'margin': 0.88,
                'dark_mean': 0.95, 'dark_min_window': 0.9, 'top_mood_label': 'dark ominous music'}


_OK_MEAS = {'raw_lufs': -20, 'clip_runs': 0, 'seconds': 120, 'lufs': -18.2, 'true_peak_db': -2, 'transients_per_min': 0,
            'centroid_hz_median': 300, 'rel_80_500_db': -3, 'hp200_drop_db': 5, 'beat_autocorr': 0, 'beat_period_s': 0,
            'longest_dropout_s': 0}
_OK_LOOP = {'seam_corr': 0.99, 'seam_level_db': 0, 'seam_shape_db': 0, 'seam_dip_db': 0.5}


def selftest() -> int:
    import soundfile as sf
    fails: list[str] = []

    def check(name, cond, detail=''):
        print(f'  {"ok  " if cond else "FAIL"} {name}{(" - " + str(detail)) if detail else ""}', flush=True)
        if not cond:
            fails.append(name)

    print('briefs')
    grid = make_briefs()
    ids = [b['id'] for b in grid]
    check('built-in grid has about 340 briefs', 330 <= len(grid) <= 360, len(grid))
    fear_share = sum(1 for b in grid if b['family'] == 'fear') / len(grid)
    check('fear-weighted: most briefs are fear moods', fear_share >= 0.6, f'{fear_share:.2f}')
    check('brief ids unique', len(set(ids)) == len(ids))
    check('captions have no negations or "style of"', not any(NEGATION.search(b['caption']) for b in grid))
    check('captions under 512 characters', max(len(b['caption']) for b in grid) < 512, f'max {max(len(b["caption"]) for b in grid)}')
    every = {mood for moods in APP_FAMILIES.values() for mood in moods}
    check('every mood of every app music family is covered', {b['mood'] for b in grid} >= every,
          sorted(every - {b['mood'] for b in grid}))
    check('every fear setting is covered', {b['setting'] for b in grid if b['family'] == 'fear'} == set(FEAR_SETTINGS))
    check('fear captions name no choir or voice', not any(re.search(r'\b(choir|choral|vocals?|voices?|singing|sung)\b', b['caption'], re.I)
                                                          for b in grid if b['family'] == 'fear'))
    check('every brief has a gate profile', all(family(b) in GATES for b in grid))
    order = build_order(grid, State(Path(tempfile.gettempdir()) / 'no-such-state.json'), 1)
    first = [b['mood'] for b, _, _ in order[:6]]
    check('fear briefs are built first, the fear moods taking turns', len(set(first)) == 6 and
          all(GATE_PROFILE[m] == 'fear' for m in first) and order[-1][0]['priority'] == 1, first)
    check('seeds stable and distinct', brief_seeds(grid[0], 2) == brief_seeds(grid[0], 2) and len(set(brief_seeds(grid[0], 3))) == 3)
    if DEFAULT_BRIEFS.exists():
        file_briefs, _ = load_briefs(DEFAULT_BRIEFS)
        check('tools/music_briefs.json loads', len(file_briefs) >= 1, f'{len(file_briefs)} briefs')
        if file_briefs != grid:
            print('  note tools/music_briefs.json differs from the built-in grid (edited by hand?)')

    print('loudness and peaks')
    t = np.arange(10 * SR) / SR
    sine = as_stereo((0.1 * np.sin(2 * np.pi * 997 * t)).astype(np.float32))
    L = loudness_lufs(sine)
    check('997 Hz stereo sine at -20 dBFS reads -20 LUFS', abs(L + 20) < 0.15, f'{L:.2f}')
    tp_sig = as_stereo((0.5 * np.sin(2 * np.pi * (SR / 4) * t + np.pi / 4)).astype(np.float32))
    check('true peak sees between samples', abs(true_peak_db(tp_sig) - 20 * np.log10(0.5)) < 0.3 and
          20 * np.log10(np.abs(tp_sig).max()) < -8.5, f'{true_peak_db(tp_sig):.2f} dBTP, sample peak '
          f'{20 * np.log10(np.abs(tp_sig).max()):.2f} dBFS')
    y, gain = normalise(_fx_drone(30, 9), -20.0, -1.0)
    check('normalise to -20 LUFS, TP <= -1', abs(loudness_lufs(y) + 20) < 0.2 and true_peak_db(y) <= -0.95,
          f'{loudness_lufs(y):.2f} LUFS {true_peak_db(y):.2f} dBTP')

    print('signal gates (fear)')
    g = GATES['fear']

    def full(x, pulse='none'):
        y, ti = trim(x)
        y, _ = normalise(y, -20.0, -1.0)
        meas = {'raw_lufs': loudness_lufs(x), 'clip_runs': clip_runs(x), 'seconds': len(y) / SR,
                'lufs': loudness_lufs(y), 'true_peak_db': true_peak_db(y), **ti, **analyse(y)}
        return meas, evaluate(meas, find_loop(y), None, g, pulse)

    m, r = full(_fx_drone())
    check('dark drone passes', not r, '; '.join(r) or f'hp200 drop {m["hp200_drop_db"]} dB, centroid '
          f'{m["centroid_hz_median"]} Hz, hits {m["transients_per_min"]}/min, pulse {m["beat_autocorr"]}')
    m, r = full(_fx_drums())
    check('drum hits rejected', any('drum-like' in s for s in r) and any('beat' in s for s in r), '; '.join(r))
    m, r = full(_fx_bright())
    check('bright bed rejected', any('bright' in s for s in r), '; '.join(r))
    m, r = full(_fx_drone(low_cut=True))
    check('no low end rejected', any('low end' in s for s in r), '; '.join(r))
    m, r = full(_fx_drone(sub_only=True))
    check('sub-only bed fails the 200 Hz phone check', any('phone check' in s for s in r), '; '.join(r))
    tt = np.arange(int(100 * SR), dtype=np.float64) / SR
    heavy = (0.5 * np.sin(2 * np.pi * 55 * tt) + 0.3 * np.sin(2 * np.pi * 110 * tt) + 0.06 * np.sin(2 * np.pi * 330 * tt)
             + 0.04 * np.sin(2 * np.pi * 660 * tt)) * (1 + 0.2 * np.sin(2 * np.pi * tt / 7))
    heavy = np.stack([heavy, heavy], axis=1).astype(np.float32)
    before = hp200_drop_db(heavy)
    fixed, cut = rebalance(heavy, g['max_hp200_drop_db'] - 2.0, g['max_hp200_drop_db'] - 4.0)
    after = hp200_drop_db(fixed)
    check('a sub-heavy bed is mastered to pass the phone check', before > g['max_hp200_drop_db'] and 0 < cut <= 12.0
          and after <= g['max_hp200_drop_db'] - 3.0, f'{before:.1f} dB lost before, {after:.1f} dB after a {cut} dB low cut')
    same, cut0 = rebalance(_fx_drone(30.0))
    dipped = _fx_drone(60.0)
    env = np.ones(len(dipped), np.float32)
    env[20 * SR:25 * SR] = 10 ** (-20 / 20)
    dipped = dipped * env[:, None]
    held, lift = ride(dipped)
    check('a 5 s stretch 20 dB down is lifted back into the music', longest_quiet_s(dipped) > 4 and longest_quiet_s(held)
          <= g['max_quiet_s'] and lift > 8, f'{longest_quiet_s(dipped)} s quiet before, {longest_quiet_s(held)} s after')
    check('a steady bed is not ridden', ride(_fx_drone(30.0))[1] == 0.0)
    env[20 * SR:25 * SR] = 1e-3
    ok_w, sung = [0.02] * 27, [0.02] * 27
    sung[5] = 0.6
    check('a bed with one sung spot is cut to its clean part', clean_stretch(
        {'voice_by_window': sung, 'dark_by_window': [0.9] * 27}, g) == (30.0, 140.0))
    check('a clean bed is not cut, one sung all through has no clean part',
          clean_stretch({'voice_by_window': ok_w, 'dark_by_window': [0.9] * 27}, g) is None
          and clean_stretch({'voice_by_window': [0.02, 0.6] * 13, 'dark_by_window': [0.9] * 26}, g) is None)
    check('a real hole is still rejected', any('all but stops' in s for s in evaluate(
        {**_OK_MEAS, 'longest_quiet_s': longest_quiet_s(ride(_fx_drone(60.0) * env[:, None])[0])}, _OK_LOOP, None, g, 'none')))
    check('a balanced bed is left untouched', cut0 == 0.0 and same is not None)
    check('a pure sub bed stays rejected after the low cut', hp200_drop_db(rebalance(_fx_drone(30.0, sub_only=True))[0])
          > g['max_hp200_drop_db'])
    notes_meas = {**_OK_MEAS, 'transients_per_min': 12.0}
    check('sparse piano notes are not counted as drum hits, the same hits without a note palette are',
          not evaluate(notes_meas, _OK_LOOP, None, g, 'none', 'eerie', notes=True)
          and any('drum-like' in s for s in evaluate(notes_meas, _OK_LOOP, None, g, 'none', 'eerie')))
    x = _fx_drone()
    x[int(50 * SR):int(53 * SR)] = 0
    m, r = full(x)
    check('3 s dropout rejected', any('silence gap' in s for s in r), '; '.join(r))
    x = _fx_drone(100)
    fade = np.linspace(1, 0, 8 * SR, dtype=np.float32)[:, None]
    x = np.concatenate([x, _fx_drone(8, 4) * fade, np.zeros((6 * SR, 2), np.float32)])
    y, ti = trim(x)
    check('fade-out and silent tail trimmed', 100 <= len(y) / SR <= 105.0, f'{len(y) / SR:.1f} s kept, {ti["trim_tail_s"]} s cut')
    check('short bed rejected', any('too short' in s for s in full(_fx_drone(60))[1]))
    cl = np.clip(_fx_drone() * 6, -1, 1)
    check('clamped audio counted as clipped', clip_runs(cl) > 0 and clip_runs(_fx_drone()) == 0)

    print('loop point')
    xb = _fx_drone(130, 12)
    lb = find_loop(xb)
    baked = bake_loop(xb, lb) if lb else xb
    step = float(np.abs(baked[0] - baked[-1]).max())
    typical = float(np.percentile(np.abs(np.diff(baked, axis=0)), 99.9))
    check('a baked loop runs from its last sample straight into its first', lb is not None and step <= 2 * typical
          and abs(len(baked) / SR - (lb['end_s'] - lb['start_s'] - lb['crossfade_s'])) < 0.01,
          f'end-to-start step {step:.4f}, 99.9% step {typical:.4f}')
    xp, mix = _fx_periodic()
    lp = find_loop(xp)
    ok = lp is not None and abs(mix(lp['start_s'] + 2) - mix(lp['end_s'] - 2)) < 0.12 and lp['end_s'] - lp['start_s'] >= 60
    check('seam windows match on a fixture with a known cycle', ok,
          lp and f'start {lp["start_s"]} s, end {lp["end_s"]} s, corr {lp["seam_corr"]}, shape {lp["seam_shape_db"]} dB')
    i0 = lp['start_sample'] if lp else 0
    check('loop start is an upward zero crossing', lp is not None and xp.mean(1)[i0 - 1] <= 0 < xp.mean(1)[i0])
    x = _fx_drone(130, 11)
    lp = find_loop(x)
    check('steady drone loops with a good seam', lp is not None and lp['seam_corr'] >= 0.8, lp and lp['seam_corr'])
    tt = np.arange(int(130 * SR)) / SR
    tone = (0.2 * np.sin(2 * np.pi * 55.0 * tt) + 0.1 * np.sin(2 * np.pi * 82.5 * tt)).astype(np.float32)
    tone = np.stack([tone, tone], 1)
    s0, per = int(10 * SR), SR / 55.0
    e_anti = s0 + int(round((int(100 * 55) + 0.5) * per))          # half a cycle out of phase with the start
    hole = seam_dip_db(tone, s0, e_anti, 4 * SR)
    check('anti-phase seam on a held tone is measured as a hole', hole > 6, f'{hole:.1f} dB')
    e_fix = _align_end(tone, s0, e_anti, 4 * SR, int(0.025 * SR))
    check('end nudged into phase fills the hole', seam_dip_db(tone, s0, e_fix, 4 * SR) < 1.0,
          f'{seam_dip_db(tone, s0, e_fix, 4 * SR):.2f} dB after moving {e_fix - e_anti} samples')
    lp = find_loop(tone)
    check('loop on a held tone has no cross-fade hole', lp is not None and lp['seam_dip_db'] <= 2.0, lp and lp['seam_dip_db'])
    check('a loop with a hole is rejected', any('cancels itself' in r for r in evaluate(
        dict(_OK_MEAS), {**_OK_LOOP, 'seam_dip_db': 12.0}, None, GATES['fear'], 'none')))
    clap_ok = {'p_voice_max_window': 0.01, 'margin': 0.5, 'fit_cosine': 0.3, 'best_negative': 'drums',
               'p_best_negative': 0.1, 'p_positive': 0.6}
    check('dark/ominous gate: a fear bed that reads peaceful is rejected', any('not dark' in r for r in evaluate(
        dict(_OK_MEAS), _OK_LOOP, {**clap_ok, 'dark_mean': 0.3, 'dark_min_window': 0.1, 'top_mood_label': 'relaxing'},
        GATES['fear'], 'none')))
    check('dark/ominous gate: one light 10 s stretch is rejected', any('stretch' in r for r in evaluate(
        dict(_OK_MEAS), _OK_LOOP, {**clap_ok, 'dark_mean': 0.9, 'dark_min_window': 0.2}, GATES['fear'], 'none')))
    check('dark/ominous gate: a dark fear bed passes', not evaluate(
        dict(_OK_MEAS), _OK_LOOP, {**clap_ok, 'dark_mean': 0.95, 'dark_min_window': 0.8}, GATES['fear'], 'none'))
    check('a bright mood that sounds like horror is rejected, a dark-allowed mood is not',
          any('horror' in r for r in evaluate(dict(_OK_MEAS), _OK_LOOP, {**clap_ok, 'dark_mean': 0.9,
                                                                         'dark_min_window': 0.8},
                                              GATES['calm'], 'none', 'wonder'))
          and not evaluate(dict(_OK_MEAS), _OK_LOOP, {**clap_ok, 'dark_mean': 0.9, 'dark_min_window': 0.8},
                           GATES['calm'], 'none', 'emotional_piano'))
    check('a rhythmic mood may have a beat and drums', not evaluate(
        {**_OK_MEAS, 'transients_per_min': 120, 'beat_autocorr': 0.9}, _OK_LOOP, None, GATES['rhythmic'], 'beat'))

    print('GPU courtesy')
    seq = iter([(3300, 8151), (3300, 8151), (400, 8151)])
    calls = {'busy': 0, 'sleeps': 0}
    guard = GpuGuard(smi=lambda: next(seq), sleep=lambda s: calls.__setitem__('sleeps', calls['sleeps'] + 1))
    res = guard.wait(lambda: 0, lambda: None, on_busy=lambda: calls.__setitem__('busy', calls['busy'] + 1))
    check('waits while another process holds 3 GB, then goes', res == 'ok' and calls['sleeps'] == 2 and calls['busy'] == 1, calls)
    check('our own VRAM is not counted as someone else', GpuGuard(smi=lambda: (6000, 8151)).check(5700)[0])
    check('2.5 GB used by others means wait', not GpuGuard(smi=lambda: (2500, 8151)).check(0)[0])
    check('8 GB card with a 300 MiB desktop is free', GpuGuard(smi=lambda: (300, 8151)).check(0)[0])
    clock = {'t': 0.0}
    g2 = GpuGuard(smi=lambda: (5000, 8151), poll_s=120, max_wait_s=600, clock=lambda: clock['t'],
                  sleep=lambda s: clock.__setitem__('t', clock['t'] + s))
    check('gives up after the wait limit', g2.wait(lambda: 0, lambda: None) == 'timeout' and clock['t'] >= 600)
    check('stop request ends the wait', g2.wait(lambda: 0, lambda: 'stop time') == 'stop')

    def no_smi():
        raise FileNotFoundError('nvidia-smi')
    check('nvidia-smi missing means no GPU work', GpuGuard(smi=no_smi).wait(lambda: 0, lambda: None) == 'error')

    print('overnight loop')
    codes = iter([3, 1, 3, 0])
    naps = []
    res = overnight(lambda: next(codes), Stopper(Path(tempfile.gettempdir()) / 'no-such-bank-dir'), sleep=naps.append)
    check('a taken GPU and one crash are retried, then it finishes', res == 0 and len(naps) == 3, (res, naps))
    res = overnight(lambda: 1, Stopper(Path(tempfile.gettempdir()) / 'no-such-bank-dir'), sleep=lambda s: None)
    check('five crashes in a row give up', res == 1)
    late = Stopper(Path(tempfile.gettempdir()) / 'no-such-bank-dir', '07:00', now=lambda: dt.datetime(2026, 12, 21, 6, 59, 59))
    check('the stop time ends the loop', overnight(lambda: 3, late, sleep=lambda s: late.__setattr__(
        'now', lambda: dt.datetime(2026, 12, 21, 7, 0, 1))) == 2)
    check('out-of-memory errors are recognised', _oom(RuntimeError('CUDA error: out of memory')) and
          not _oom(RuntimeError('shape mismatch')))

    class _Proc:
        def __init__(self, done_after=None):
            self.polls, self.done_after, self.killed = 0, done_after, False

        def poll(self):
            self.polls += 1
            return 0 if self.done_after is not None and self.polls > self.done_after else None

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            return -9

    ticks = {'t': 0.0}
    nap = lambda s: ticks.__setitem__('t', ticks['t'] + s)   # noqa: E731
    stuck = _Proc()
    quiet = Path(tempfile.gettempdir()) / 'no-such-bank-dir' / 'build.log'
    res = run_watched(['x'], quiet, 600.0, popen=lambda cmd: stuck, clock=lambda: ticks['t'], sleep=nap)
    check('a builder whose log stops moving is killed after the hang limit', res == HUNG and stuck.killed
          and 600 <= ticks['t'] <= 630, (res, ticks['t']))
    with tempfile.TemporaryDirectory() as td:
        moving = Path(td) / 'build.log'
        busy = _Proc(done_after=80)

        def nap_and_log(s):
            nap(s)
            with open(moving, 'a', encoding='utf-8') as fh:
                fh.write('line\n')

        res = run_watched(['x'], moving, 600.0, popen=lambda cmd: busy, clock=lambda: ticks['t'], sleep=nap_and_log)
        check('a builder that keeps logging runs to its end', res == 0 and not busy.killed, (res, busy.polls))
    codes = iter([HUNG, HUNG, 0])
    check('a stuck builder is started again', overnight(lambda: next(codes), Stopper(
        Path(tempfile.gettempdir()) / 'no-such-bank-dir'), sleep=lambda s: None) == 0)
    check('six stuck builders in a row give up', overnight(lambda: HUNG, Stopper(
        Path(tempfile.gettempdir()) / 'no-such-bank-dir'), sleep=lambda s: None) == 1)

    print('stop time')
    n = dt.datetime(2026, 12, 20, 23, 0)
    check('07:00 at 23:00 means tomorrow', next_deadline('07:00', n) == dt.datetime(2026, 12, 21, 7, 0))
    check('07:00 at 02:00 means today', next_deadline('07:00', n.replace(hour=2)) == dt.datetime(2026, 12, 20, 7, 0))
    st = Stopper(Path(tempfile.gettempdir()) / 'no-such-bank-dir', '07:00', now=lambda: dt.datetime(2026, 12, 21, 6, 59))
    check('a candidate that cannot finish before the stop time is not started', st.reason(need_s=90) is not None
          and st.reason(need_s=0) is None)

    with tempfile.TemporaryDirectory(prefix='music_bank_selftest_') as td:
        tdp = Path(td)
        print('locks and index')
        lk = tdp / 'x.lock'
        lk.write_text(json.dumps({'pid': 2 ** 22 + 12345, 'time': time.time()}))
        a = FileLock(lk)
        check('stale lock (dead pid) is taken over', a.acquire())
        check('held lock blocks a second taker', not FileLock(lk, timeout_s=0).acquire())
        a.release()
        check('lock released', not lk.exists())
        check('pid check: this process is alive, pid 0 is not', pid_alive(os.getpid()) and not pid_alive(0))
        bank = tdp / 'bank'
        write_json_atomic(bank / 'index.json', {'version': 1, 'beds': [{'id': 'X', 'mood': 'dread', 'status': 'reserved:run1',
                                                                        'used_by': 'run1', 'seconds': 1}]})
        add_to_index(bank, [{'id': 'X', 'mood': 'dread', 'status': 'unused', 'seconds': 2},
                            {'id': 'Y', 'mood': 'eerie', 'status': 'unused', 'seconds': 3}])
        idx = read_index(bank / 'index.json')
        bx = {b['id']: b for b in idx['beds']}
        check('index merge keeps status and app keys', bx['X']['status'] == 'reserved:run1' and bx['X']['used_by'] == 'run1'
              and bx['X']['seconds'] == 2 and bx['Y']['status'] == 'unused')
        check('no temp or lock files left', not list(bank.glob('*.tmp')) and not (bank / 'index.lock').exists())
        (bank / 'index.json').write_text('{broken')
        try:
            add_to_index(bank, [{'id': 'Z', 'mood': 'cold'}])
            check('corrupt index is never overwritten', False)
        except ValueError:
            check('corrupt index is never overwritten', (bank / 'index.json').read_text() == '{broken')

        print('build loop (fake model, fake CLAP)')
        bank = tdp / 'bank2'
        briefs = [grid[0], grid[60]]
        gen = _FakeGen()

        def mk(bb=briefs, cands=2):
            return Builder(bank, bb, gen, _FakeScorer(), GpuGuard(smi=lambda: (300, 8151)), Stopper(bank),
                           candidates=cands, seconds=120, model={'name': 'fake'}, keep_rejects=0)
        code = mk().run()
        idx = read_index(bank / 'index.json')
        check('4 beds kept and indexed', code == 0 and len(idx['beds']) == 4 and gen.calls == 4,
              f'code {code}, {len(idx["beds"])} beds, {gen.calls} calls')
        e = idx['beds'][0] if idx['beds'] else {}
        need = {'id', 'mood', 'tags', 'seconds', 'lufs', 'clap', 'seed', 'model', 'licence', 'created', 'loop', 'sha256', 'status',
                'file', 'duration', 'loop_point', 'clap_scores'}
        check('index entries have the required fields', need <= set(e), f'missing {sorted(need - set(e))}')
        check("index fields have the types musicbank.py reads", isinstance(e.get('duration'), float)
              and e.get('loop_point', 'missing') is None and isinstance(e.get('clap'), float)
              and isinstance(e.get('licence'), str) and 'commercial' in e.get('licence', '')
              and (e.get('loop') or {}).get('baked') is True, {k: e.get(k) for k in ('duration', 'loop_point', 'clap')})
        f = bank / e.get('file', 'missing')
        info = sf.info(str(f)) if f.exists() else None
        check('bed is 48 kHz 16-bit stereo FLAC in its mood folder', info is not None and info.samplerate == SR and
              info.channels == 2 and info.subtype == 'PCM_16' and f.parent.name == e['mood'])
        if info is not None:
            yy, _ = sf.read(str(f), dtype='float32', always_2d=True)
            check('stored bed is at the app bed level (-18.2 LUFS), tail trimmed',
                  abs(loudness_lufs(yy) - BED_LOUDNESS) < 0.3 and len(yy) / SR < 116,
                  f'{loudness_lufs(yy):.2f} LUFS, {len(yy) / SR:.1f} s')
            check('sha256 matches the file', sha256_file(f) == e['sha256'])
        code = mk().run()
        check('second run resumes and makes nothing', code == 0 and gen.calls == 4)
        code = mk(cands=3).run()
        check('asking for a 3rd candidate makes only the new seeds', code == 0 and gen.calls == 6, gen.calls)
        (bank / 'STOP').write_text('')
        check('STOP file stops before generating', mk([grid[100]], 1).run() == 2 and gen.calls == 6)
        check('a fresh STOP file is kept', not clear_old_stop(bank) and (bank / 'STOP').exists())
        check('an old STOP file is cleared', clear_old_stop(bank, time.time() + 2 * STOP_STALE) and not (bank / 'STOP').exists())
        check('spot-check list written', bool(list((bank / 'logs').glob('spotcheck-*.txt'))))
        check('bank folder keeps itself out of git', (bank / '.gitignore').read_text().strip().endswith('*'))

    print('CLAP (CPU, optional)')
    beds = PROJECT / 'assets' / 'generated' / 'music'
    dark, up = beds / 'dread-1.wav', beds / 'upbeat.wav'
    if (CLAP_DIR / 'config.json').exists() and dark.exists() and up.exists():
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        sc = ClapScorer()

        def load(p):
            z, sr = sf.read(str(p), dtype='float32', always_2d=True)
            z = as_stereo(z)
            return sps.resample_poly(z, SR, sr, axis=0).astype(np.float32) if sr != SR else z
        dread_brief = next(b for b in grid if b['mood'] == 'dread')
        cd, cu = sc.score(load(dark), dread_brief['clap_text']), sc.score(load(up), dread_brief['clap_text'])
        check("app's synthesized dread bed passes CLAP", cd['margin'] > 0 and cd['p_voice_max_window'] <= 0.15,
              f'brief {cd["p_positive"]:.2f} vs {cd["best_negative"]} {cd["p_best_negative"]:.2f}, voice {cd["p_voice_max_window"]:.2f}')
        check("app's upbeat bed fails CLAP", cu['margin'] < 0,
              f'brief {cu["p_positive"]:.2f} vs {cu["best_negative"]} {cu["p_best_negative"]:.2f}')
        check("dark/ominous check: the dread bed reads dark, the upbeat bed does not",
              cd['dark_mean'] >= GATES['fear']['clap_min_dark'] and cu['dark_mean'] < 0.4
              and any('not dark' in r for r in evaluate({**_OK_MEAS}, _OK_LOOP, cu, GATES['fear'], 'none')),
              f'dread {cd["dark_mean"]:.2f}, upbeat {cu["dark_mean"]:.2f} ("{cu["top_mood_label"]}")')
    else:
        print('  skip (CLAP weights or the app beds assets/generated/music/{dread-1,upbeat}.wav not found)')

    print(f'\n{"SELFTEST PASSED" if not fails else "SELFTEST FAILED: " + ", ".join(fails)}')
    return 0 if not fails else 1


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def setup_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s', '%Y-%m-%d %H:%M:%S')
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.FileHandler(log_dir / 'build.log', encoding='utf-8'), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False


def parse_gates(items: list[str]) -> dict:
    out: dict = {k: dict(v) for k, v in GATES.items()}
    for it in items or []:
        k, _, v = it.partition('=')
        fam, _, key = k.rpartition('.')
        for f in ([fam] if fam else list(out)):
            if f not in out or key not in out[f]:
                raise SystemExit(f'unknown gate {k!r}; profiles {sorted(out)}, keys: {", ".join(sorted(GATES["fear"]))}')
            out[f][key] = float(v)
    return out


STOP_STALE = 600  # Seconds: a STOP file older than this was meant for a build that has long ended.


def clear_old_stop(bank: Path, now: float | None = None) -> bool:
    """The app leaves a STOP file when a video needs the graphics card (musicbank.give_way), and nothing took it away: every build
    started after that made nothing, and the bank would have run dry. A fresh one still stops the build."""
    stop = Path(bank) / 'STOP'
    try:
        if (now or time.time()) - stop.stat().st_mtime > STOP_STALE:
            stop.unlink()
            log.info('an old STOP file was cleared')
            return True
    except OSError:
        pass
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--selftest', action='store_true', help='check the code without the model or the GPU')
    ap.add_argument('--write-briefs', action='store_true', help='write the built-in brief grid to --briefs and exit')
    ap.add_argument('--dry-run', action='store_true', help='list what would be made; load nothing')
    ap.add_argument('--briefs', type=Path, default=DEFAULT_BRIEFS)
    ap.add_argument('--bank', type=Path, default=DEFAULT_BANK)
    ap.add_argument('--mood', action='append', help='only these moods (repeat or comma-separate)')
    ap.add_argument('--only', help='only these brief ids (comma-separated)')
    ap.add_argument('--limit-briefs', type=int, help='at most this many briefs (after filters)')
    ap.add_argument('--candidates', type=int, help='seeded candidates per brief (default: briefs file, else 2)')
    ap.add_argument('--seconds', type=float, help='seconds per candidate (default: briefs file, else 150)')
    ap.add_argument('--stop-at', help='local time HH:MM to stop (next occurrence); a candidate is not started if it cannot finish')
    ap.add_argument('--max-minutes', type=float, help='stop after this many minutes')
    ap.add_argument('--keep-rejects', type=int, default=10, help='keep up to N rejected candidates in _rejects/ for listening')
    ap.add_argument('--retry-errors', action='store_true', help='try again candidates that failed with an error')
    ap.add_argument('--gate', action='append', default=[], metavar='[fear.|calm.|rhythmic.]KEY=VALUE',
                    help='override a quality gate')
    ap.add_argument('--target-lufs', type=float, default=BED_LOUDNESS, help='stored bed loudness (the app bed level)')
    ap.add_argument('--config-path', default='acestep-v15-turbo', help='ACE-Step model folder under models/acestep15')
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--guidance', type=float, help='CFG strength (non-turbo models only)')
    ap.add_argument('--no-offload', action='store_true')
    ap.add_argument('--no-bpm', action='store_true', help='let the model choose the tempo')
    ap.add_argument('--gpu-others-mib', type=int, default=1536, help='wait if another process holds more than this')
    ap.add_argument('--gpu-need-mib', type=int, default=6200, help='VRAM this builder needs (peak measured ~6.0 GB)')
    ap.add_argument('--gpu-poll-s', type=float, default=30.0, help='seconds between GPU checks while waiting')
    ap.add_argument('--overnight', action='store_true',
                    help='unattended mode: run the builder as a child process again and again until every brief is '
                         'done or --stop-at comes; a busy/taken GPU or a crash is waited out (60 s) and retried')
    ap.add_argument('--gpu-max-wait-min', type=float, default=30.0,
                    help='give up (exit 3, run again later) after waiting this long for a busy GPU; overnight '
                         'runs pass a long wait together with --stop-at')
    ap.add_argument('--hang-min', type=float, default=10.0,
                    help='--overnight: kill and restart the builder when its log has not moved for this long '
                         '(a candidate takes under a minute; a GPU wait logs every poll)')
    a = ap.parse_args(argv)

    if a.selftest:
        logging.basicConfig(level=logging.WARNING)
        return selftest()
    if a.write_briefs:
        briefs = make_briefs()
        write_json_atomic(a.briefs, briefs_document(briefs))
        print(f'wrote {len(briefs)} briefs to {a.briefs}')
        return 0
    if a.stop_at and not re.fullmatch(r'([01]?\d|2[0-3]):[0-5]\d', a.stop_at):
        ap.error('--stop-at wants HH:MM')

    briefs, defaults = load_briefs(a.briefs)
    if a.mood:
        moods = {m.strip() for v in a.mood for m in v.split(',') if m.strip()}
        briefs = [b for b in briefs if b['mood'] in moods]
    if a.only:
        only = {s.strip() for s in a.only.split(',')}
        briefs = [b for b in briefs if b['id'] in only]
    if a.limit_briefs:
        briefs = briefs[:a.limit_briefs]
    candidates = a.candidates or int(defaults.get('candidates', 2))
    seconds = a.seconds or float(defaults.get('seconds', 150))
    gates = parse_gates(a.gate)

    if a.dry_run:
        st = State(a.bank / 'build_state.json')
        todo = build_order(briefs, st, candidates, a.retry_errors)
        per: dict[str, int] = {}
        for b, _, _ in todo:
            per[b['mood']] = per.get(b['mood'], 0) + 1
        print(f'{len(briefs)} briefs, {len(todo)} candidates to make ({seconds:.0f} s each): {per}')
        print(f'rough GPU time: {len(todo) * (seconds * 0.22 + 12) / 3600:.1f} h (measured on the RTX 5050: about 45 s '
              'per 150 s candidate, checks overlapped)')
        for b, sig, seed in todo[:8]:
            print(f'  {bed_id(b, sig, seed)}: {b["caption"][:110]}...')
        return 0

    setup_logging(a.bank / 'logs')
    clear_old_stop(a.bank)
    if a.overnight:
        child = [arg for arg in (argv if argv is not None else sys.argv[1:]) if arg != '--overnight']
        script = str(Path(__file__).resolve())
        log.info('overnight mode: %s %s', Path(sys.executable).name, ' '.join(child))
        return overnight(lambda: run_watched([sys.executable, '-I', script, *child], a.bank / 'logs' / 'build.log',
                                             a.hang_min * 60),
                         Stopper(a.bank, a.stop_at, a.max_minutes))
    try:
        import acestep  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as e:
        log.error('this needs the music sidecar venv (.tools/music-venv): %s', e)
        return 1
    for need in (ACE_DIR / a.config_path, ACE_DIR / 'vae', CLAP_DIR / 'config.json'):
        if not need.exists():
            log.error('missing %s', need)
            return 1

    lock = FileLock(GPU_LOCK)
    if not lock.acquire():
        log.error('another music builder is running (%s)', GPU_LOCK)
        return 4
    try:
        stopper = Stopper(a.bank, a.stop_at, a.max_minutes)
        if stopper.deadline:
            log.info('will stop by %s', f'{stopper.deadline:%Y-%m-%d %H:%M}')
        gen = AceGenerator(a.config_path, a.steps, a.guidance, not a.no_offload, not a.no_bpm, a.bank / 'logs')
        guard = GpuGuard(others_mib=a.gpu_others_mib, need_mib=a.gpu_need_mib, poll_s=a.gpu_poll_s,
                         max_wait_s=a.gpu_max_wait_min * 60)
        b = Builder(a.bank, briefs, gen, ClapScorer(), guard, stopper, candidates=candidates, seconds=seconds,
                    gates=gates, target_lufs=a.target_lufs, keep_rejects=a.keep_rejects, retry_errors=a.retry_errors,
                    model=model_info(a.config_path, a.steps, a.guidance, not a.no_offload))
        try:
            return b.run()
        except Exception:  # noqa: BLE001
            log.exception('build failed')
            return 1
    finally:
        lock.release()


if __name__ == '__main__':
    raise SystemExit(main())
