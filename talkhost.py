"""The talking host: our own invented man, filmed on this PC saying parts of a finished long video, and cut into it.

    .venv\\Scripts\\python.exe talkhost.py plan RUN      which sentences he says to the camera (seconds, free)
    .venv\\Scripts\\python.exe talkhost.py make RUN      the whole work: film, sharpen, cut in (about 5 hours for 10 minutes, free)

RUN is a run's id or its folder. The video itself (long1.mp4) is never changed: the one with him is long1_host.mp4 beside it.
Everything runs here (LongCat-Video-Avatar in .tools/comfy-longcat, Real-ESRGAN): no Claude, no internet, no cost. About 2
minutes of filming for each second of him, so the 16 pieces of a ten-minute video take about 5 hours. Stopped in the middle, the same command goes on.

The rhythm is the owner's: about 10 seconds of him, then about 20 of pictures. He says whole sentences, starts after the
cold open, never covers a name, a date, a map, a document or a real person's face, and never has the last word.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE / '.tools' / 'comfy-longcat' / 'kit'
COMFY_PYTHON = HERE / '.tools' / 'comfy-longcat' / 'ComfyUI_windows_portable' / 'python_embeded' / 'python.exe'
STILL = HERE / 'assets' / 'host' / 'talking' / 'H1.png'  # The man every piece is filmed from. Our own, nobody real.
FACE_FILES = ('host_832x480.png', 'words.pt')  # The same picture at the film's size, and how he should behave.
WIDTH, HEIGHT, FPS = 1920, 1080, 30
FILM_FPS, FIRST_WINDOW, NEXT_WINDOW = 25, 93, 80  # A film is 93 frames, or 80 more for every further window.
FILM_MINUTES = 1.8  # Minutes of work for one second of film, measured on this PC (three pieces, 25 December 2026).
LEAD, REST = 0.16, 0.16  # Seconds of quiet he gets before the first word and after the last one.
SHORTEST, BEST, LONGEST = 5.0, 9.5, 12.6  # Seconds he speaks at a time.
PICTURES = 18.0  # Seconds of pictures between two appearances...
FEWEST_PICTURES, MOST_PICTURES = 11.0, 42.0  # ...and how far that may bend around what must stay visible.
FIRST_FROM, FIRST_BEST = 7.5, 14.0  # The video opens on its pictures.
END_CLEAR = 9.0  # The end of the video is the last picture's.
SLIVER = 1.2  # A rest of a picture shorter than this, beside him, is a flash.
SHARE = 0.41  # How much of the sharpened picture is used: at full strength his hair looks like wire.
CLOSER = 0.82  # Every third time he is a little closer.
RUN_ID = re.compile(r'[0-9a-f]{32}')
VOICE, TIMES, SUBTITLES, RESULT = 'voice1.wav', 'voice1.json', 'subs1.ass', 'long1_host.mp4'
log = logging.getLogger(__name__)


class HostError(RuntimeError):
    """The host cannot be filmed: the reason, in words for the owner."""


# ---------------------------------------------------------------- what a finished video leaves for him

def keep(folder: Path, narration: np.ndarray, rate: int, lines: list[dict], duration: float, starts: list[float],
         chapters: list[Path]) -> None:
    """Called when a long video is finished: its clean voice, when each sentence is said, and its subtitles alone."""
    from voice import write_wav  # Here: this module also runs without the app.
    level = float(np.abs(narration).max()) if len(narration) else 0.0
    write_wav(folder / VOICE, narration * (0.7 / level) if level > 0 else narration, rate)
    (folder / SUBTITLES).write_text(only_subtitles([path.read_text(encoding='utf-8') for path in chapters], starts), encoding='utf-8')
    (folder / TIMES).write_text(json.dumps({'duration': round(float(duration), 3), 'lines': lines}, ensure_ascii=False, indent=1),
                                encoding='utf-8')


def _seconds(text: str) -> float:
    hours, minutes, seconds = text.split(':')
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _ass_time(seconds: float) -> str:
    units = max(0, round(seconds * 100))
    return f'{units // 360000}:{units // 6000 % 60:02d}:{units // 100 % 60:02d}.{units % 100:02d}'


def only_subtitles(chapters: list[str], starts: list[float]) -> str:
    """The chapters' caption files as one for the whole video, with nothing but the subtitles in it."""
    if not chapters:
        return ''
    head = chapters[0].split('Dialogue:')[0]
    rows = []
    for text, start in zip(chapters, starts):
        for line in text.splitlines():
            parts = line.split(',', 9)
            if line.startswith('Dialogue:') and len(parts) == 10 and parts[3].strip() == 'Sub':
                parts[1], parts[2] = _ass_time(_seconds(parts[1]) + start), _ass_time(_seconds(parts[2]) + start)
                rows.append(','.join(parts))
    return head + '\n'.join(rows) + '\n'


# ---------------------------------------------------------------- where he appears

def windows_for(seconds: float) -> int:
    """How many film windows hold this many seconds."""
    return max(1, math.ceil((seconds * FILM_FPS - FIRST_WINDOW) / NEXT_WINDOW - 1e-6) + 1)


def film_seconds(windows: int) -> float:
    return (FIRST_WINDOW + NEXT_WINDOW * (windows - 1)) / FILM_FPS


def protected(shots: list[dict], labels: list[dict]) -> list[tuple[float, float]]:
    """The times that belong to what is on the screen: names and dates, cards, maps, documents, real people."""
    spans = [(float(row['start']), float(row['end'])) for row in labels]
    for shot in shots:
        kind = str(shot.get('kind') or '')
        if (shot.get('card') or shot.get('victim') or shot.get('is_person')
                or kind in ('portrait', 'person', 'document', 'page', 'map', 'newspaper', 'card')):
            spans.append((float(shot['start']), float(shot['end'])))
    return sorted(spans)


def choose(lines: list[dict], duration: float, *, shots=(), labels=()) -> list[dict]:
    """The sentences he says to the camera: [{'first', 'last', 'start', 'end', 'on', 'off'}].

    start and end are his words, on and off the time he is on the screen. All appearances are chosen together, so that the
    rhythm (BEST seconds of him, PICTURES seconds without him) comes out best over the whole video.
    """
    spans = protected(list(shots), list(labels))
    cuts = sorted({round(float(shot['start']), 3) for shot in shots})
    options = []
    for first in range(len(lines)):
        begin = float(lines[first]['start'])
        before = begin - (float(lines[first - 1]['end']) if first else 0.0)
        for last in range(first, len(lines) - 1):  # Never the last sentence of the story.
            end = float(lines[last]['end'])
            said, after = end - begin, float(lines[last + 1]['start']) - end
            if said > LONGEST or last > first and float(lines[last]['start']) - float(lines[last - 1]['end']) > 1.4:
                break  # Too long for him, or a held silence inside: that one belongs to a picture.
            if said < SHORTEST or before < 0.1 or after < 0.1:
                continue
            on, off = begin - min(LEAD, before * 0.6), end + min(0.3, after * 0.6)
            for a, b in spans:  # A map that comes just after his last word, a name that leaves just before his first: cut there.
                on, off = b if on < b <= begin + 0.03 else on, a if end - 0.05 <= a < off else off
            if on < FIRST_FROM or off > duration - END_CLEAR or any(on < b and off > a for a, b in spans):
                continue
            price = 0.8 * abs(math.log(said / BEST))
            earlier, later = [cut for cut in cuts if cut < on - 0.05], [cut for cut in cuts if cut > off + 0.05]
            price += 0.7 * (bool(earlier) and on - earlier[-1] < SLIVER) + 0.7 * (bool(later) and later[0] - off < SLIVER)
            under = lambda *sources: sum(max(0.0, min(off, float(shot['end'])) - max(on, float(shot['start']))) for shot in shots
                                         if shot.get('source') in sources) / (off - on)
            price += 0.35 * under('archive') - 0.6 * under('ai')  # He takes the place of a painted picture before a real one's.
            options.append({'first': first, 'last': last, 'start': round(begin, 3), 'end': round(end, 3), 'on': round(on, 3),
                            'off': round(off, 3), 'price': price})
    options.sort(key=lambda row: row['on'])
    best: list[tuple[float, int]] = []

    def gap_price(gap: float) -> float:
        return 1.6 * abs(math.log(max(gap, 0.5) / PICTURES)) + 2.5 * max(0.0, gap - MOST_PICTURES) / PICTURES

    for place, row in enumerate(options):
        price, came = 1.2 * abs(math.log(row['on'] / FIRST_BEST)) + 2.5 * max(0.0, row['on'] - MOST_PICTURES) / PICTURES, -1
        for other in range(place):
            gap = row['on'] - options[other]['off']
            if gap >= FEWEST_PICTURES and best[other][0] + gap_price(gap) < price:
                price, came = best[other][0] + gap_price(gap), other
        best.append((price + row['price'], came))
    if not options:
        return []
    place = min(range(len(options)), key=lambda i: best[i][0] + gap_price(max(PICTURES, duration - options[i]['off'])))
    chosen = []
    while place >= 0:
        chosen.append(options[place])
        place = best[place][1]
    return [{key: value for key, value in row.items() if key != 'price'} for row in reversed(chosen)]


def make_plan(folder: Path) -> dict:
    """The plan of one finished video (host1/plan.json). Made once: what was filmed for it stays right."""
    kept = folder / 'host1' / 'plan.json'
    if kept.is_file():
        return json.loads(kept.read_text(encoding='utf-8'))
    for name, what in (('long1.mp4', 'its finished video'), (VOICE, 'its clean voice'), (TIMES, 'its sentence times'), (SUBTITLES, 'its subtitles')):
        if not (folder / name).is_file():
            raise HostError(f'{what.capitalize()} ({name}) is not in {folder}. A video made before the talking host existed has no '
                            'clean voice kept, so he can only be added to newer ones.')
    times = json.loads((folder / TIMES).read_text(encoding='utf-8'))
    read = lambda name, empty: json.loads((folder / name).read_text(encoding='utf-8')) if (folder / name).is_file() else empty
    shots = [part for chapter in read('shots1.json', []) for part in chapter.get('parts', []) if 'start' in part and 'end' in part]
    labels = [row for row in (read('edit1.json', {}) or {}).get('labels') or [] if 'start' in row and 'end' in row]
    rows = choose(times['lines'], times['duration'], shots=shots, labels=labels)
    if not rows:
        raise HostError('No sentence of this video is free for the host: every one has a name, a map, a document or a face on the screen.')
    for number, row in enumerate(rows, 1):
        before = row['start'] - (times['lines'][row['first'] - 1]['end'] if row['first'] else 0.0)
        lead = min(LEAD, before * 0.8)
        row.update(name=f'H{number:02d}', film_from=round(row['start'] - lead, 3), closer=number % 3 == 0,
                   windows=windows_for(row['end'] - row['start'] + lead + REST),
                   says=' '.join(line['text'] for line in times['lines'][row['first']:row['last'] + 1]))
    plan = {'duration': times['duration'], 'pieces': rows, 'share': round(sum(row['off'] - row['on'] for row in rows) / times['duration'], 3)}
    kept.parent.mkdir(exist_ok=True)
    _write(kept, json.dumps(plan, ensure_ascii=False, indent=1))
    return plan


def _write(path: Path, text: str) -> None:
    spare = path.with_suffix('.tmp')
    spare.write_text(text, encoding='utf-8')
    os.replace(spare, path)


# ---------------------------------------------------------------- filming

def read_voice(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), 'rb') as stream:
        if stream.getsampwidth() != 2:
            raise HostError(f'{path.name} is not a 16-bit sound file.')
        samples = np.frombuffer(stream.readframes(stream.getnframes()), '<i2').reshape(-1, stream.getnchannels())
        return samples.astype(np.float32).mean(1) / 32768, stream.getframerate()


def piece_sound(voice: np.ndarray, rate: int, piece: dict) -> np.ndarray:
    """What he says in one piece: his words, then silence to the end of the film, so his mouth is closed there."""
    total = round(film_seconds(piece['windows']) * rate)
    first, last = round(piece['film_from'] * rate), round((piece['end'] + 0.06) * rate)
    part = voice[first:last][:total]
    fade = min(len(part) // 2, round(0.01 * rate))
    out = np.zeros(total, np.float32)
    out[:len(part)] = part
    if fade:
        out[:fade] *= np.linspace(0, 1, fade)
        out[len(part) - fade:len(part)] *= np.linspace(1, 0, fade)
    return out


def ready() -> str:
    """'' when the host can be filmed on this PC, else what is missing."""
    for path, what in ((COMFY_PYTHON, 'The film engine'), (KIT / 'film_pieces.py', 'The film kit'), (KIT / 'sharpen.py', 'The sharpener'),
                       (STILL, 'The picture of the host'), *((STILL.parent / name, 'A file of the host') for name in FACE_FILES)):
        if not path.is_file():
            return f'{what} is not on this PC ({path.name}).'
    return ''


class Stopped(HostError):
    """The app is closing. What was filmed is kept."""


def film(folder: Path, plan: dict, say=print, stop=None) -> None:
    """Films every piece that is not there yet, then sharpens it. Goes on where it stopped. stop() says True when the work
    has to end now."""
    problem = ready()
    if problem:
        raise HostError(problem)
    base = folder / 'host1'
    voice, rate = read_voice(folder / VOICE)
    for piece in plan['pieces']:
        place = base / 'pieces' / piece['name']
        place.mkdir(parents=True, exist_ok=True)
        for name in FACE_FILES:
            if not (place / name).is_file():
                shutil.copyfile(STILL.parent / name, place / name)
        sound = np.clip(piece_sound(voice, rate, piece) * 32767, -32768, 32767).astype('<i2').tobytes()
        with wave.open(str(place / 'line10.wav'), 'wb') as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(rate)
            stream.writeframes(sound)
    films, sharp = base / 'films', base / 'sharp'
    films.mkdir(exist_ok=True)
    sharp.mkdir(exist_ok=True)
    missing = lambda place: [piece for piece in plan['pieces'] if not (place / f'{piece["name"]}.mp4').is_file()]
    count = len(plan['pieces'])

    def tell() -> None:
        left = missing(films)
        hours = sum(FILM_MINUTES * film_seconds(piece['windows']) for piece in left) / 60
        say(f'Filming the host: {count - len(left)} of {count} pieces done, about '
            + (f'{hours:.0f} hours left.' if hours >= 1.5 else f'{max(5, round(hours * 12) * 5)} minutes left.'))
    if left := missing(films):
        _run([sys.executable, '-u', '-X', 'utf8', 'film_pieces.py', *(piece['name'] for piece in left), '--from', base / 'pieces', '--to', films],
             KIT, 'the filming', base / 'film.log', tell, stop)
    if left := missing(sharp):
        say(f'Sharpening the host: {len(left)} pieces...')
        _run([COMFY_PYTHON, '-s', KIT / 'sharpen.py', films, sharp, str(SHARE), *(piece['name'] for piece in left)], KIT, 'the sharpening',
             base / 'film.log', None, stop)


def _run(command: list, place: Path, what: str, book: Path, tell=None, stop=None) -> None:
    """Runs one of the kit's programs to its end; its own words go to the book. Ended together with what it started when stop() says so."""
    with book.open('ab') as log_file:
        process = subprocess.Popen([str(part) for part in command], cwd=place, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        told = 0.0
        try:
            while process.poll() is None:
                if stop is not None and stop():
                    raise Stopped('Stopped. What was filmed is kept: start it again and it goes on from there.')
                if tell is not None and time.monotonic() - told > 60:
                    tell()
                    told = time.monotonic()
                time.sleep(1)
        finally:
            if process.poll() is None:  # The film engine is a program of its own, started by this one: both end.
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
                process.wait(30)
    if process.returncode:
        words = book.read_bytes()[-2000:].decode('utf-8', 'replace').strip().splitlines()
        raise HostError(f'The host is not finished: {what} stopped ({words[-1][:300] if words else process.returncode}). Start it again: it goes on from there.')


# ---------------------------------------------------------------- one filmed piece, as it is shown

def _tool(name: str) -> str:
    found = shutil.which(name) or next(iter(sorted((HERE / '.tools' / 'ffmpeg').glob(f'*/bin/{name}.exe'))), None)
    if not found:
        raise HostError(f'{name} was not found.')
    return str(found)


def _frames(path: Path, width: int, height: int):
    process = subprocess.Popen([_tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', str(path), '-an', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                               stdout=subprocess.PIPE, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    size = width * height * 3
    try:
        while len(data := process.stdout.read(size)) == size:
            yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
    finally:
        process.stdout.close()
        process.kill()
        process.wait()


def _smooth(values: np.ndarray, spread: float) -> np.ndarray:
    reach = int(3 * spread)
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / spread) ** 2)
    return np.convolve(np.pad(values, (reach, reach), mode='edge'), kernel / kernel.sum(), 'valid')


def grade(picture: np.ndarray) -> np.ndarray:
    """One step towards the pictures: a little less colour, darker shadows, soft edges. His skin stays alive."""
    value = picture.astype(np.float32) / 255
    grey = cv2.cvtColor(value, cv2.COLOR_BGR2GRAY)[..., None]
    value = np.clip((grey + (value - grey) * 0.87) * np.float32([1.03, 1.0, 0.98]), 0, 1)
    value *= 0.95 + 0.05 * value
    return np.clip(value * _vignette(picture.shape[0], picture.shape[1]), 0, 1) * 255


def _vignette(height: int, width: int, _kept: dict = {}) -> np.ndarray:  # noqa: B006 - kept on purpose
    if (height, width) not in _kept:
        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        away = np.clip(np.hypot((x / width - 0.5) * 1.1, y / height - 0.5) - 0.30, 0, 1)
        _kept[height, width] = (1 - 0.20 * away / 0.45)[..., None].astype(np.float32)
    return _kept[height, width]


class Talker:
    """A filmed piece at 30 frames a second in the video's size: steady colours, whole movements, his framing."""

    def __init__(self, small: Path, sharp: Path, closer: bool = False):
        info = json.loads(subprocess.run([_tool('ffprobe'), '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height',
                                          '-of', 'json', str(sharp)], capture_output=True, text=True, check=True).stdout)['streams'][0]
        self.width, self.height = info['width'], info['height']
        self.frames = [cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 98])[1] for frame in _frames(sharp, self.width, self.height)]
        self.small = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in _frames(small, 832, 480)]
        self.count = min(len(self.frames), len(self.small))
        if self.count < FIRST_WINDOW:
            raise HostError(f'{small.name} is too short ({self.count} frames).')
        crop = CLOSER if closer else 0.968
        scale = max(WIDTH / self.width, HEIGHT / self.height) / crop
        left = WIDTH / 2 - scale * self.width / 2 + (WIDTH * (1 / crop - 1) * 0.03 if closer else 0)
        top = HEIGHT / 2 - scale * self.height / 2 + (HEIGHT * (1 / crop - 1) * 0.38 if closer else 0)  # Closer keeps his head in.
        self.place = np.float32([[scale, 0, left], [0, scale, top]])
        self.tone = self._steady()
        self.flow: tuple | None = None

    def frame(self, number: int) -> np.ndarray:
        return cv2.imdecode(self.frames[number], cv2.IMREAD_COLOR)

    def _steady(self) -> np.ndarray:
        """The wall behind him never changes in his picture, so a change of its colour is the film's: taken out again."""
        size = (240, 135)
        still = cv2.imdecode(np.fromfile(STILL, np.uint8), cv2.IMREAD_COLOR)
        cut = round(still.shape[0] * self.width / self.height)
        side = (still.shape[1] - cut) // 2
        still = still[:, side:side + cut] if side >= 0 else still
        soft = lambda im: cv2.GaussianBlur(cv2.resize(im, size, interpolation=cv2.INTER_AREA), (0, 0), 2).astype(np.float32)
        want = soft(still)
        y, x = np.mgrid[0:size[1], 0:size[0]]
        wall = (y < 100) & ((x < 40) | (x > 200))
        rows = []
        for number in range(self.count):
            have, row = soft(self.frame(number)), []
            for channel in range(3):
                a, b = have[..., channel][wall], want[..., channel][wall]
                gain = float(np.clip(((a - a.mean()) * (b - b.mean())).mean() / max(a.var(), 1), 0.8, 1.25))
                row += [gain, float(np.clip(b.mean() - gain * a.mean(), -30, 30))]
            rows.append(row)
        table = np.array(rows)
        return np.stack([_smooth(table[:, i], FILM_FPS * 0.4) for i in range(6)], 1)

    def at(self, seconds: float) -> np.ndarray:
        """The picture `seconds` into the film: his nearest frame, moved along the way to the next one."""
        where = min(max(seconds * FILM_FPS, 0), self.count - 1)
        near = int(round(where))
        part = where - near
        picture = self.frame(near)
        other = near + (1 if part > 0 else -1)
        if abs(part) > 0.06 and 0 <= other < self.count:
            if self.flow is None or self.flow[0] != (near, other):
                flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(self.small[near], self.small[other], None)
                flow = cv2.resize(flow, (self.width, self.height)) * np.float32([self.width / 832, self.height / 480])
                self.flow = ((near, other), flow)
            move = self.flow[1] * abs(part)
            y, x = np.mgrid[0:self.height, 0:self.width].astype(np.float32)
            picture = cv2.remap(picture, x - move[..., 0], y - move[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        big = cv2.warpAffine(picture, self.place, (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        tone = self.tone[near].astype(np.float32)
        return grade(np.clip(big * tone[[0, 2, 4]] + tone[[1, 3, 5]], 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- the cut

def _hd(path: Path) -> bool:
    """Whether the video says its colours are BT.709 (render_studio since 25 December). An older one says nothing."""
    out = subprocess.run([_tool('ffprobe'), '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=color_space', '-of', 'csv=p=0', str(path)],
                         capture_output=True, text=True, check=True).stdout
    return 'bt709' in out


def draw(folder: Path, piece: dict, hd: bool = True) -> tuple[Path, int, int]:
    """One appearance as a clip with its subtitles: (file, first frame in the video, frames)."""
    base = folder / 'host1'
    first, last = round(piece['on'] * FPS), round(piece['off'] * FPS)
    talker = Talker(base / 'films' / f'{piece["name"]}.mp4', base / 'sharp' / f'{piece["name"]}.mp4', piece.get('closer', False))
    last = min(last, int((piece['film_from'] + talker.count / FILM_FPS) * FPS))  # Never past the end of his film.
    out = base / f'cut_{piece["name"]}.mp4'
    colours = 'scale=out_color_matrix=bt709:out_range=tv,' if hd else ''
    shift = f'setpts=PTS+{first / FPS:.6f}/TB,ass={SUBTITLES},setpts=PTS-{first / FPS:.6f}/TB,'
    encoder = subprocess.Popen([_tool('ffmpeg'), '-v', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS),
                                '-i', '-', '-vf', f'{shift}{colours}format=yuv420p', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '12',
                                str(out.relative_to(folder))], stdin=subprocess.PIPE, cwd=folder, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    noise = np.random.default_rng(first)
    grain = [cv2.GaussianBlur(noise.normal(0, 1, (HEIGHT + 64, WIDTH + 64)).astype(np.float32), (0, 0), 0.7) for _ in range(4)]
    grain = [sheet / sheet.std() for sheet in grain]
    for number in range(first, last + 1):  # One more than is shown: FFmpeg lets go of an overlay with its last picture.
        picture = talker.at(number / FPS - piece['film_from'])
        y, x = noise.integers(0, 64, 2)
        picture += grain[noise.integers(4)][y:y + HEIGHT, x:x + WIDTH, None] * 2.4  # The pictures have grain, so he has.
        encoder.stdin.write(np.clip(picture + 0.5, 0, 255).astype(np.uint8).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise HostError(f'{piece["name"]} could not be drawn.')
    return out, first, last - first


def cut_in(folder: Path, plan: dict, say=print) -> Path:
    """long1_host.mp4: the finished video with him on the screen in his pieces. Its sound is not touched."""
    source, hd, parts = folder / 'long1.mp4', _hd(folder / 'long1.mp4'), []
    for number, piece in enumerate(plan['pieces'], 1):
        say(f'Drawing the host: {number} of {len(plan["pieces"])}...')
        parts.append(draw(folder, piece, hd))
    inputs, chain, before = [], [], '0:v'
    for number, (path, first, frames) in enumerate(parts, 1):
        inputs += ['-i', str(path.relative_to(folder))]
        chain.append(f'[{number}:v]setpts=PTS-STARTPTS+{first / FPS:.6f}/TB[h{number}]')
        chain.append(f"[{before}][h{number}]overlay=eof_action=pass:format=yuv420:enable='between(t,{(first - 0.5) / FPS:.5f},{(first + frames - 0.5) / FPS:.5f})'[v{number}]")
        before = f'v{number}'
    tags = 'setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv,' if hd else ''
    chain.append(f'[{before}]{tags}format=yuv420p[out]')
    (folder / 'host1' / 'cut.txt').write_text(';\n'.join(chain), encoding='utf-8')
    say('Cutting the host into the video...')
    made = folder / 'host1' / RESULT
    common = [_tool('ffmpeg'), '-v', 'error', '-nostdin', '-y', '-i', 'long1.mp4', *inputs, '-/filter_complex', 'host1/cut.txt', '-map', '[out]', '-map', '0:a',
              '-c:a', 'copy', '-r', str(FPS)]
    for codec in (['-c:v', 'h264_nvenc', '-preset', 'p7', '-tune', 'hq', '-rc', 'vbr', '-cq', '18', '-b:v', '0', '-maxrate', '28M', '-bufsize', '56M', '-spatial-aq', '1'],
                  ['-c:v', 'libx264', '-preset', 'medium', '-crf', '18']):
        result = subprocess.run([*common, *codec, '-movflags', '+faststart', str(made.relative_to(folder))], cwd=folder, capture_output=True, text=True,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if not result.returncode:
            break
    else:
        raise HostError(f'The video with the host could not be written: {result.stderr[-400:]}')
    length = lambda path: int(subprocess.run([_tool('ffprobe'), '-v', 'error', '-select_streams', 'v', '-count_packets', '-show_entries', 'stream=nb_read_packets',
                                              '-of', 'csv=p=0', str(path)], capture_output=True, text=True, check=True).stdout.strip().strip(','))
    if abs(length(made) - length(source)) > 1:
        raise HostError(f'The video with the host has {length(made)} pictures, the one without him {length(source)}. It is not used.')
    os.replace(made, folder / RESULT)
    for path, *_ in parts:
        path.unlink(missing_ok=True)
    return folder / RESULT


def make(folder: Path, say=print, stop=None) -> Path:
    plan = make_plan(folder)
    film(folder, plan, say, stop)
    return cut_in(folder, plan, say)


def possible(folder: Path) -> bool:
    """Whether the host can be added to this video: its voice was kept, and he can be filmed here."""
    return all((folder / name).is_file() for name in (VOICE, TIMES, SUBTITLES, 'long1.mp4')) and not ready()


def folder_of(name: str) -> Path:
    path = HERE / 'outputs' / 'autopilot' / name if RUN_ID.fullmatch(name) else Path(name)
    if not path.is_dir():
        raise HostError(f'There is no video folder {path}.')
    return path.resolve()


def tell(plan: dict) -> str:
    clock = lambda at: f'{int(at // 60)}:{at % 60:04.1f}'
    rows = [f'{len(plan["pieces"])} appearances, {plan["share"]:.0%} of the video']
    return '\n'.join(rows + [f'{row["name"]}  {clock(row["on"])} to {clock(row["off"])}  {row["says"][:90]}' for row in plan['pieces']])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('plan', 'make', 'cut'))
    parser.add_argument('run')
    args = parser.parse_args(argv)
    try:
        folder = folder_of(args.run)
        plan = make_plan(folder)
        print(tell(plan))
        if args.what == 'make':
            print(make(folder))
        elif args.what == 'cut':
            print(cut_in(folder, plan))
    except HostError as problem:
        print(problem, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
