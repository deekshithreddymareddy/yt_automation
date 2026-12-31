"""Real recorded background sounds for the videos: sea, wind, rain, fire, trains, crowds, horses and wagons, old boats.

    .venv/Scripts/python.exe tools/sound_library_build.py

The sounds come from the USC Optical Sound Effects Library at the Internet Archive (the "SSE" and "Red" libraries): effects
recorded for Hollywood films over fifty years, given away under CC0 (no rights reserved). Only items whose own page carries
the CC0 mark are taken: many other "public domain" sound libraries there are commercial ones that somebody mislabelled.
Each file is fetched once, its steadiest stretch is cut out and made into a loop without a seam, at the loudness
youtuber/soundstyle.py expects (FILE_LUFS), and written as assets/sfx/real/<kind>-<name>.wav, with sources.json beside it.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import longedit  # noqa: E402
from youtuber import soundstyle  # noqa: E402

FOLDER = ROOT / 'assets' / 'sfx' / 'real'
AGENT = {'User-Agent': 'history-video-research/1.0'}
PAUSE = 2.0  # Seconds between two requests.
LONGEST, SHORTEST, SEAM = 60.0, 9.0, 2.0  # Seconds of a loop, and of the crossfade that hides its join.
RATE = soundstyle.RATE
PEAK = 10 ** (-12 / 20)  # No sample of a loop is louder than this.

# kind: [(item, the start of the file's name)], the best first. Each was checked with a listening model (CLAP): only recordings
# that it names as what they are. (A "crowd" made by soundstyle.py was heard as wind; a flat beach's surf too.)
SOUNDS = {
    'sea': [('SSE_Library_WATER', 'SURF/WATRSurf_Close up surf'), ('SSE_Library_WATER', 'SURF/WATRSurf_Surf; medium distance')],
    'wind': [('SSE_Library_WIND', 'GENERAL/WIND_Cold Arctic wind'), ('SSE_Library_WIND', 'GENERAL/WIND_Jim Cook'),
             ('SSE_Library_WIND', 'GENERAL/WIND_Whistling wind')],
    'rain': [('Red_Library_Nature_Rain', 'R10-04-Heavy Rain and Wind'), ('Red_Library_Nature_Rain', 'R30-24-Rain on Roof'),
             ('Red_Library_Nature_Rain', 'R30-25a-Steady Heavy Rain')],
    'fire': [('Red_Library_Fire', 'R09-66-Close Up Burning Fire'), ('Red_Library_Fire', 'R09-65-Kindling Fire'),
             ('Red_Library_Fire', 'R09-67-Small Crackling Fire')],
    'train': [('SSE_Library_TRAINS', 'STEAM/TRNSteam_Steam train engine puffs to full speed')],
    'crowd': [('SSE_Library_CROWDS', 'CONVERSATION/CRWDConv_Interior crowd walla'), ('Red_Library_Crowds_Mixed', 'R08-40-Men and Women at Gathering')],
    'horses': [('Red_Library_Wagons', 'R26-15-Horses and Wagons on Hard Surface'), ('Red_Library_Wagons', 'R26-16-Horses and Wagons on Dirt'),
               ('Red_Library_Wagons', 'R23-65-Horses and Wagon')],
    'traffic': [('Red_Library_Ambience_3', 'R25-11-1930s Urban Traffic')],
    # 29 December 2026: nine minutes about a lost bomber had no engine and no step in them.
    # (item, name, (from, to) seconds, engines): the part that is heard as a plane; a bomber has four engines that never run quite alike.
    'plane': [('SSE_Library_AIRCRAFT', 'PROP/AEROProp_L5 airplane flying in', (8, 42), 4), ('Red_Library_Aircraft_Props', 'R02-36-Prop Plane Fly By', (0, 23), 4)],
    'ship': [('Red_Library_Creaks', 'R28-03-Large Wood Ship Creaking')],
    'steps': [('Red_Library_Footsteps_3', 'R11-01-Footsteps on Gravel')],
    'steps_snow': [('Red_Library_Footsteps_2', 'R10-35-Footsteps in Deep Snow')],
    'steps_leaves': [('Red_Library_Footsteps_2', 'R10-44-Footsteps in Leaves')],
    'steps_wood': [('Red_Library_Footsteps_1', 'R10-09-Heavy Boots on Wooden Floor')],
    'jungle': [('SSE_Library_AMBIENCE', 'TROPICAL/AMBTrop_Jungle background 1'), ('SSE_Library_AMBIENCE', 'TROPICAL/AMBTrop_Jungle background 2')],
    'stream': [('SSE_Library_WATER', 'FLOW/WATRFlow_Gentle river or stream flowing')],
    'radio': [('Red_Library_Communications', 'R18-23-Shortwave Radio Tunes Randomly')],
}


def ask(address: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(address, headers=AGENT), timeout=60) as got:
        return got.read()


def engines(audio: np.ndarray, count: int) -> np.ndarray:
    """One engine as several: the same recording over itself, each a little slower and begun elsewhere, so they beat against each other."""
    size, out = len(audio), np.zeros_like(audio, dtype=np.float32)
    for number in range(count):
        at = (np.arange(size) * (1.0 - 0.035 * number) + size * number / count) % (size - 1)
        low, part = at.astype(int), (at % 1.0)[:, None].astype(np.float32)
        out += (audio[low] * (1 - part) + audio[low + 1] * part) / np.sqrt(count)
    return out


def loop(audio: np.ndarray) -> np.ndarray:
    """The steadiest stretch of a recording as a loop: its end melts into its start."""
    size = len(audio)
    want = min(int(LONGEST * RATE), size - int(1.0 * RATE))  # The first and last half second is often a fade.
    step = RATE // 2
    level = np.array([10 * np.log10(np.mean(np.square(audio[at:at + step], dtype=np.float64)) + 1e-9) for at in range(0, size - step + 1, step)])
    count = want // step
    best = min(range(1, max(2, len(level) - count)), key=lambda first: (float(np.ptp(np.percentile(level[first:first + count], (5, 95)))), first))
    piece = audio[best * step:best * step + want].astype(np.float32)
    seam = int(min(SEAM * RATE, len(piece) // 4))
    rise = np.sin(np.linspace(0, np.pi / 2, seam, dtype=np.float32))[:, None]
    body = piece[seam:].copy()
    body[-seam:] = body[-seam:] * rise[::-1] + piece[:seam] * rise
    return body


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    pages: dict[str, list[dict]] = {}
    sources = []
    for kind, wanted in SOUNDS.items():
        for item, start, *cut in wanted:
            target = FOLDER / f"{kind}-{re.sub(r'[^a-z0-9]+', '_', start.split('/')[-1].lower())[:40]}.wav"
            if item not in pages:
                page = json.loads(ask(f'https://archive.org/metadata/{item}'))
                if 'publicdomain/zero' not in str(page['metadata'].get('licenseurl')):
                    raise SystemExit(f'{item} carries no CC0 mark')
                pages[item] = [row['name'] for row in page['files'] if row['name'].lower().endswith('.flac')]
                time.sleep(PAUSE)
            name = next((name for name in pages[item] if name.startswith(start)), None)
            if name is None:
                print('not there:', item, start)
                continue
            sources.append({'file': target.name, 'kind': kind, 'name': name, 'page': f'https://archive.org/details/{item}',
                            'licence': 'CC0 1.0', 'from': 'USC Optical Sound Effects Library'})
            if target.is_file():
                continue
            with tempfile.TemporaryDirectory() as room:
                raw = Path(room) / 'sound.flac'
                raw.write_bytes(ask(f'https://archive.org/download/{item}/{urllib.parse.quote(name)}'))
                audio = soundstyle.decode(raw)
            if cut:
                audio = engines(audio[int(cut[0][0] * RATE):int(cut[0][1] * RATE)], cut[1])
            audio = soundstyle.highpass(audio, 60.0)  # The rumble of old film equipment; no speaker plays it, but it eats loudness.
            if len(audio) < SHORTEST * RATE:
                print('too short:', name)
                continue
            made = loop(audio)
            made *= 10 ** ((soundstyle.FILE_LUFS - longedit.loudness(made, RATE)) / 20)
            made = np.tanh(made / PEAK) * PEAK  # One knock or thunderclap must not jump out from under the voice.
            soundstyle._write_wav(target, made)
            print(f'{target.name:52} {len(made) / RATE:5.1f} s  peak {20 * np.log10(np.abs(made).max() + 1e-9):6.1f} dB  {name[:70]}', flush=True)
            time.sleep(PAUSE)
    (FOLDER / 'sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    try:
        main()
    except urllib.error.HTTPError as problem:
        raise SystemExit(f'The Internet Archive refused ({problem.code}); try again later') from None
