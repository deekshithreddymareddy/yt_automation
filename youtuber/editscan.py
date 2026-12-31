"""The measuring half of the edit check (EDIT_HOOKS.md H16): what is really in a finished video file.

  scan(video)          one pass over the picture: change per frame, brightness, a small copy every third of a second,
                       the red rule and the letters of the typewriter labels, how much each frame looks like the host
  sound(video)         one pass over the sound: loudness, true peak, silences, and a small mono copy to measure pauses
  find_cuts, host_runs, box_share, motion, signature, find_labels, read_label

Only numpy, OpenCV, Pillow and the project's ffmpeg. It writes nothing and changes nothing. One ffmpeg at a time.

The picture is decoded in `threads` lanes side by side (each lane is a piece of the file), every second frame, at
320x180. A cut is therefore found to within a frame or so. With keys=True only the keyframes are read, many times
faster; that is enough when the shot list already holds the times and the file has a keyframe about every second.
"""
from __future__ import annotations

import functools
import json
import logging
import math
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

from local_runtime import ROOT, executable

log = logging.getLogger(__name__)
RATE = 15  # Frames looked at per second.
WIDE, HIGH = 320, 180
EVERY = 5  # A small copy is kept of every fifth frame looked at.
PICTURE = (slice(12, 131), slice(27, 240))  # Clear of the tag, the labels, the captions and the corner window.
CORNER = (1456, 794, 416, 234)  # presenter.CORNER and CORNER_ZOOM: where the host's window has been so far.
CORNER_ZOOM = 1.15
LABEL_X, LABEL_RULE, LABEL_TOP = 112, 836, 854  # longedit._fear_ass: the red rule, and the letters under it.
LABEL_STEP, LABEL_PITCH = 23.0, 22.7  # The rule is drawn 23 pixels a letter; the letters themselves sit 22.7 apart.
BASELINE = 13  # The letters' cells are drawn this much lower than they sit in the strip.
STRIP_X, STRIP_HIGH, STRIPS = 100, 50, 4  # The letters' strip, cut in four pieces of 320 pixels.
RULE_X = 100  # The colour row starts here (luma pixels).
AUDIO_RATE = 24000
WINDOWLESS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def probe(video) -> dict:
    done = subprocess.run([executable('ffprobe'), '-v', 'error', '-show_entries', 'format=duration,bit_rate:stream=codec_type,'
                           'width,height,avg_frame_rate', '-of', 'json', str(video)], capture_output=True, text=True,
                          encoding='utf-8', errors='replace', creationflags=WINDOWLESS)
    if done.returncode:
        raise RuntimeError(f'{Path(video).name} cannot be read: {done.stderr.strip()[-200:]}')
    data = json.loads(done.stdout)
    picture = next((s for s in data['streams'] if s['codec_type'] == 'video'), None)
    if picture is None:
        raise RuntimeError(f'{Path(video).name} has no picture.')
    top, _, bottom = picture['avg_frame_rate'].partition('/')
    return {'duration': float(data['format']['duration']), 'width': picture['width'], 'height': picture['height'],
            'fps': float(top) / float(bottom or 1), 'audio': any(s['codec_type'] == 'audio' for s in data['streams'])}


def key_times(video) -> list[float]:
    """When the file has a keyframe: read from the packets, nothing is decoded."""
    done = subprocess.run([executable('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                           'packet=pts_time,flags', '-of', 'csv=p=0', str(video)], capture_output=True, text=True,
                          creationflags=WINDOWLESS)
    return sorted(float(line.split(',')[0]) for line in done.stdout.splitlines() if ',K' in line and line[0].isdigit())


def keys_will_do(video, apart: float = 1.1) -> bool:
    """True when the file has a keyframe about every second, so that every shot of a list with times has one to look at."""
    times = key_times(video)
    return len(times) > 2 and float(np.median(np.diff(times))) <= apart


def _full(luma: np.ndarray) -> np.ndarray:
    """Studio range (16-235) to 0-255, as the eye and the rules read it."""
    return np.clip((luma.astype(np.float32) - 16.0) * (255.0 / 219.0), 0, 255)


def _tiny(frame: np.ndarray, zone, size) -> np.ndarray:
    return cv2.resize(frame[zone], size, interpolation=cv2.INTER_AREA)


def _box_zone() -> tuple[slice, slice]:
    x, y, width, height = (value / 6 for value in CORNER)
    return slice(round(y) + 2, round(y + height) - 6), slice(round(x) + 2, round(x + width) - 2)


BOX = _box_zone()


class Lane:
    """One piece of the file, frame after frame."""

    def __init__(self):
        self.first = self.last = None
        self.diff, self.frac, self.luma, self.rule, self.tiny, self.box = [], [], [], [], [], []
        self.copies, self.copy_at, self.strips = [], [], []

    def take(self, number: int, small: np.ndarray, rule: np.ndarray | None, strip: np.ndarray | None, keys: bool) -> None:
        zone = small[PICTURE]
        if self.last is None:
            self.first = zone.copy()
            self.diff.append(0.0), self.frac.append(0.0)
        else:
            change = cv2.absdiff(zone, self.last)
            self.diff.append(float(change.mean()) * 1.164), self.frac.append(float((change > 10).mean()))
        self.last = zone.copy()
        self.luma.append(float(_full(zone).mean()))
        self.tiny.append(_tiny(small, PICTURE, (30, 17))), self.box.append(_tiny(small, BOX, (22, 11)))
        if keys or number % EVERY == 0:
            self.copies.append(small.copy()), self.copy_at.append(number)
        if rule is not None:
            self.rule.append(rule.copy())
            if rule_length(rule) >= 8 and number % 2 == 0:
                self.strips.append((number, strip.copy()))


def rule_length(row: np.ndarray, least: float = 158.0) -> int:
    """How many columns (4 luma pixels each) of the row are the label's red rule, from its left end; 0 for none.
    The rule is the most saturated red there is on the screen and always starts at the same pixel."""
    start = round((LABEL_X - RULE_X) / 4)
    if row[start:start + 4].min() < least or row[:start - 1].max() > row[start + 1] - 18:
        return 0
    level = max(least - 12, float(np.median(row[start:start + 6])) - 34)
    under = np.nonzero(row[start:] < level)[0]
    return int(under[0]) if len(under) else 0


def _graph(lanes: int, wide: int, high: int, keys: bool) -> tuple[str, int]:
    """The filter graph and the height of one lane's frame: the small picture, the colour row, the letters' strip."""
    labels = (wide, high) == (1920, 1080)
    rows, parts = HIGH + (1 + STRIPS * STRIP_HIGH if labels else 0), []
    for lane in range(lanes):
        head = f'[{lane}:v]' + ('' if keys else f'fps={RATE},') + 'format=yuv420p'
        if not labels:
            parts.append(f'{head},extractplanes=y,scale={WIDE}:{HIGH}:flags=area[l{lane}]')
            continue
        pieces = ''.join(f'[y{lane}{n}]' for n in range(STRIPS + 1))
        parts.append(f'{head},extractplanes=y+v[y{lane}][v{lane}];[y{lane}]split={STRIPS + 1}{pieces};'
                     f'[y{lane}0]scale={WIDE}:{HIGH}:flags=area[s{lane}];'
                     f'[v{lane}]crop=640:2:{RULE_X // 2}:{LABEL_RULE // 2},scale={WIDE}:1:flags=area[r{lane}];'
                     + ''.join(f'[y{lane}{n + 1}]crop={WIDE}:{STRIP_HIGH}:{STRIP_X + n * WIDE}:{LABEL_TOP}[t{lane}{n}];'
                               for n in range(STRIPS))
                     + f'[s{lane}][r{lane}]' + ''.join(f'[t{lane}{n}]' for n in range(STRIPS))
                     + f'vstack=inputs={STRIPS + 2}[l{lane}]')
    parts.append(''.join(f'[l{lane}]' for lane in range(lanes)) + f'vstack=inputs={lanes}[out]' if lanes > 1 else '[l0]null[out]')
    return ';'.join(parts), rows


def scan(video, *, keys: bool = False, threads: int = 2, hwaccel: str | None = None, host: bool = True,
         _card: str | None = None) -> dict:
    """Everything the check needs from the picture. threads lanes are decoded side by side (one thread each).
    hwaccel ('cuda') lets the graphics card decode: only when no video is being painted or rendered. When it cannot, the
    processor does it."""
    if hwaccel:
        try:
            return scan(video, keys=keys, threads=threads, host=host, _card=hwaccel)
        except RuntimeError:
            log.warning('The graphics card could not read %s; the processor reads it', Path(video).name)
    about = probe(video)
    duration = about['duration']
    lanes = 1 if keys or duration < 20 else max(1, threads)
    frames = math.ceil(duration * RATE / lanes)
    piece = frames / RATE
    graph, rows = _graph(lanes, about['width'], about['height'], keys)
    command = [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin']
    for lane in range(lanes):
        command += (['-hwaccel', _card] if _card else []) + ['-threads', '1' if lanes > 1 else str(threads)]
        command += ['-skip_frame', 'nokey' if keys else 'noref', '-skip_loop_filter', 'all']
        if lanes > 1:
            command += ['-ss', f'{lane * piece:.4f}', '-t', f'{piece:.4f}']
        command += ['-an', '-i', str(video)]
    command += ['-filter_complex', graph, '-map', '[out]', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-']
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=WINDOWLESS)
    done, size, number = [Lane() for _ in range(lanes)], WIDE * rows * lanes, 0
    try:
        while True:
            raw = process.stdout.read(size)
            if len(raw) < size:
                break
            stack = np.frombuffer(raw, np.uint8).reshape(lanes, rows, WIDE)
            for lane, picture in zip(done, stack):
                labels = rows > HIGH
                strip = picture[HIGH + 1:].reshape(STRIPS, STRIP_HIGH, WIDE).swapaxes(0, 1).reshape(STRIP_HIGH, -1) if labels else None
                lane.take(number, picture[:HIGH], picture[HIGH].astype(np.int16) if labels else None, strip, keys)
            number += 1
        problem = process.stderr.read().decode('utf-8', 'replace')
    finally:
        process.stdout.close()
        process.wait()
        process.stderr.close()
    if not number:
        raise RuntimeError(f'No picture could be read from {Path(video).name}: {problem.strip()[-300:]}')
    if not keys and number / RATE < 0.9 * piece:  # A broken file must not pass on its first minutes.
        raise RuntimeError(f'Only {number / RATE * lanes:.0f} of {duration:.0f} s of {Path(video).name} could be read: {problem.strip()[-200:]}')
    times = key_times(video)[:number] if keys else None
    out = _join(done, times)
    out.update(about, keys=keys, video=str(video))
    out['host'], out['host_box'] = _host_match(out['tiny'], out['box']) if host else (None, None)
    return out


def _join(lanes: list[Lane], times) -> dict:
    """The lanes one after another; the first frame of a lane is compared with the last frame of the one before."""
    for before, after in zip(lanes, lanes[1:]):
        if before.last is not None and after.first is not None:
            change = cv2.absdiff(before.last, after.first)
            after.diff[0], after.frac[0] = float(change.mean()) * 1.164, float((change > 10).mean())
    count, base = sum(len(lane.diff) for lane in lanes), 0
    copy_at, strips = [], []
    for lane in lanes:
        copy_at += [base + n for n in lane.copy_at]
        strips += [(base + n, strip) for n, strip in lane.strips]
        base += len(lane.diff)
    at = np.array(times if times is not None and len(times) == count else np.arange(count) / RATE)
    joined = {name: np.concatenate([np.asarray(getattr(lane, name)) for lane in lanes if len(getattr(lane, name))])
              for name in ('diff', 'frac', 'luma', 'tiny', 'box')}
    rule = [row for lane in lanes for row in lane.rule]
    return {**joined, 'at': at, 'copies': np.concatenate([np.stack(lane.copies) for lane in lanes if lane.copies]),
            'copy_at': at[np.array(copy_at, int)], 'rule': np.array([rule_length(row) for row in rule]) if rule else None,
            'strips': [(float(at[n]), strip) for n, strip in strips]}


# ----- the host --------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _host_views() -> tuple[np.ndarray, np.ndarray] | None:
    """What he looks like full screen (two sizes) and in his window: a few frames of each of his clips."""
    folder = ROOT / 'assets' / 'host'
    pictures = [cv2.imread(str(folder / 'master.png'), cv2.IMREAD_GRAYSCALE)]
    for path in sorted((folder / 'clips').glob('*.mp4')):
        clip = cv2.VideoCapture(str(path))
        try:
            for number in range(100):
                if not clip.grab():
                    break
                if number in (35, 70, 99):
                    good, picture = clip.retrieve()
                    if good:
                        pictures.append(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
        finally:
            clip.release()
    pictures = [picture for picture in pictures if picture is not None]
    if not pictures:
        return None

    def view(picture, width, height, zoom):
        scale = max(width / picture.shape[1], height / picture.shape[0]) * zoom
        x, y = picture.shape[1] / 2, picture.shape[0] * (0.5 - 0.06 * (zoom - 1.0))
        small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        left, top = round(x * scale - width / 2), round(y * scale - height / 2)
        left, top = min(max(0, left), small.shape[1] - width), min(max(0, top), small.shape[0] - height)
        return small[top:top + height, left:left + width]

    whole = [_tiny(view(picture, WIDE, HIGH, zoom), PICTURE, (30, 17)) for picture in pictures for zoom in (1.0, 1.12)]
    x, y, width, height = (round(value / 6) for value in CORNER)
    corner = []
    for picture in pictures:
        frame = np.zeros((HIGH, WIDE), np.uint8)
        frame[y:y + height, x:x + width] = view(picture, width, height, CORNER_ZOOM)
        corner.append(_tiny(frame, BOX, (22, 11)))
    return np.stack(whole), np.stack(corner)


def _normal(pictures: np.ndarray) -> np.ndarray:
    flat = pictures.reshape(len(pictures), -1).astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-3)


def _host_match(tiny: np.ndarray, box: np.ndarray):
    """For every frame, how much the picture and the corner look like him (1 = the same)."""
    views = _host_views()
    if views is None:
        return None, None
    return (_normal(tiny) @ _normal(views[0]).T).max(axis=1), (_normal(box) @ _normal(views[1]).T).max(axis=1)


def runs(mask, least: int = 1) -> list[tuple[int, int]]:
    """The (first, one past the last) index of every stretch where mask is true."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= least]


def host_runs(seen: dict, least: float = 0.8) -> list[tuple[float, float]]:
    """When he fills the screen."""
    if seen.get('host') is None:
        return []
    at, step = seen['at'], 1 / RATE
    mask = seen['host'] > HOST_LEVEL
    return [(float(at[a]), float(at[b - 1]) + step) for a, b in runs(mask) if at[b - 1] - at[a] + step >= least]


HOST_LEVEL = 0.65  # Measured on the first video: nothing lies between 0.55 (other pictures) and 0.70 (him, under a title).
BOX_LEVEL = 0.65


# ----- cuts ------------------------------------------------------------------------------------------------------

def find_cuts(seen: dict) -> list[float]:
    """Where the picture changes from one frame to the next. A cut is a jump well above the change of the frames
    around it, over a good part of the picture."""
    diff, frac = seen['diff'], seen['frac']
    found: list[int] = []
    for i in np.flatnonzero((diff > 5) & (frac > 0.12)):
        around = np.r_[diff[max(1, i - 5):i], diff[i + 1:i + 6]]
        if len(around) and diff[i] > 3.5 * np.median(around) + 2.5 and diff[i] >= around.max() * 0.999:
            if not found or i - found[-1] > 2:
                found.append(int(i))
    return [float(seen['at'][i]) for i in found]


# ----- pictures --------------------------------------------------------------------------------------------------

def copies_in(seen: dict, start: float, end: float, edge: float = 0.2) -> np.ndarray:
    """The small copies kept between start and end, clear of both cuts."""
    at = seen['copy_at']
    inside = seen['copies'][(at >= start + edge) & (at <= end - edge)]
    if len(inside):
        return inside
    return seen['copies'][(at >= start) & (at < end)]


def _shrink(picture: np.ndarray, wide: int, high: int) -> np.ndarray:
    return cv2.resize(picture, (wide, high), interpolation=cv2.INTER_AREA).astype(np.float32)


def _even(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-6)


def signature(picture: np.ndarray) -> dict:
    """d8 and d16 (difference hashes) and a 28x14 thumbnail of the picture zone (EDIT_STYLE.md DD1 and DD2), with the
    same thumbnail without its layers from top to bottom ('across') and where its edges are ('edges')."""
    zone = picture[PICTURE].astype(np.float32)
    thumb = _shrink(zone, 28, 14)
    rows = {}
    for size in (8, 16):
        small = _shrink(zone, size + 1, size)
        rows[f'd{size}'] = (small[:, 1:] > small[:, :-1]).ravel()
    soft = cv2.GaussianBlur(zone, (0, 0), 1.5)
    edges = np.log1p(_shrink(np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)), 28, 14))
    return {**rows, 'thumb': _even(thumb), 'spread': float(thumb.std()), 'edges': _even(edges),
            'across': _even(thumb - thumb.mean(axis=1, keepdims=True))}


def relation(a: dict, b: dict, style_same: dict, alike: float) -> tuple[str | None, float]:
    """('same' | 'alike' | None, correlation). A nearly empty picture (a black or white screen) is never compared.

    0.86 of the grey thumbnail alone is not enough for 'alike': on the first video it paired 20 pictures, and 18 of them
    only shared a dark sky over snow. So what lies side by side and where the edges are have to agree as well."""
    if min(a['spread'], b['spread']) < 3.0:
        return None, 0.0
    match = float((a['thumb'] * b['thumb']).mean())
    d8, d16 = int((a['d8'] != b['d8']).sum()), int((a['d16'] != b['d16']).sum())
    close = d8 <= style_same.get('dhash8_max', 2) or d16 <= style_same.get('dhash16_max', 20)
    if match >= style_same.get('thumb_correlation_min', 0.975) or (close and match >= alike):
        return 'same', match
    if match >= alike and float((a['across'] * b['across']).mean()) >= 0.75 and float((a['edges'] * b['edges']).mean()) >= 0.4:
        return 'alike', match
    return None, match


# ----- camera ----------------------------------------------------------------------------------------------------

_FEATURES = dict(maxCorners=260, qualityLevel=0.01, minDistance=5, blockSize=5)


def motion(first: np.ndarray, last: np.ndarray) -> dict | None:
    """The camera's move between two small copies of one shot: {'zoom' in %, 'x', 'y' in % of the width, 'share' of
    the points that agree}. None when there is too little to follow, or the points do not agree (people, falling snow)."""
    mask = np.zeros_like(first)
    mask[PICTURE] = 255
    equal = cv2.createCLAHE(2.0, (4, 4))
    a, b = equal.apply(first), equal.apply(last)
    points = cv2.goodFeaturesToTrack(a, mask=mask, **_FEATURES)
    if points is None or len(points) < 14:
        return None
    moved, good, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(21, 21), maxLevel=3)
    back, again, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, winSize=(21, 21), maxLevel=3)
    kept = (good.ravel() == 1) & (again.ravel() == 1) & (np.abs(points - back).reshape(-1, 2).max(axis=1) < 0.7)
    if kept.sum() < 12:
        return None
    centre = np.float32([WIDE / 2, HIGH / 2])
    matrix, inliers = cv2.estimateAffinePartial2D(points[kept] - centre, moved[kept] - centre, method=cv2.RANSAC,
                                                  ransacReprojThreshold=0.8, maxIters=2000, confidence=0.995)
    if matrix is None or inliers.mean() < 0.5 or inliers.sum() < 10:
        return None
    zoom = math.hypot(matrix[0, 0], matrix[1, 0]) - 1
    return {'zoom': round(100 * zoom, 2), 'x': round(100 * float(matrix[0, 2]) / WIDE, 2),
            'y': round(100 * float(matrix[1, 2]) / WIDE, 2), 'share': round(float(inliers.mean()), 2)}


def move_name(move: dict | None) -> str | None:
    """The move as an editor would call it. The zoom counts by what it does at the frame's edge (half the width)."""
    if move is None:
        return None
    zoom, x, y = move['zoom'] / 2, move['x'], move['y'] * 16 / 9
    if max(abs(zoom), abs(x), abs(y)) < 0.35:
        return 'static'
    if abs(zoom) >= max(abs(x), abs(y)):
        return 'push_in' if zoom > 0 else 'pull_out'
    if abs(x) >= abs(y):
        return 'pan_right' if x < 0 else 'pan_left'
    return 'tilt_down' if y < 0 else 'tilt_up'


# ----- typewriter labels -----------------------------------------------------------------------------------------

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789,.'-:&()?!"


@functools.lru_cache(maxsize=1)
def _letters() -> tuple[list[str], np.ndarray] | None:
    """Every letter as the label draws it: white with a thin black outline, in its 23-pixel cell."""
    from PIL import Image, ImageDraw, ImageFont

    path = Path('C:/Windows/Fonts/consola.ttf')
    if not path.is_file():
        return None
    face = ImageFont.truetype(str(path), 38)
    names, inks = [], []
    for ground in (45, 130, 205):  # On a dark, a middle and a bright picture.
        for letter in LETTERS + '\u00b7\u2013':
            cell = Image.new('L', (46, 70), ground)
            ImageDraw.Draw(cell).text((12, 50), letter, font=face, fill=225, stroke_width=2, stroke_fill=16, anchor='ls')
            names.append(letter), inks.append(np.asarray(cell, np.float32)[:, 12:35])
    return names, np.stack(inks)


def find_labels(seen: dict) -> list[dict] | None:
    """Every typewriter label on the screen: {'start', 'end', 'text', 'sure'}, found by its red rule and read letter by
    letter. None when this kind of video cannot be read (not 1080p, or only keyframes were looked at)."""
    if seen.get('rule') is None or seen['keys']:
        return None
    at, lengths, found = seen['at'], seen['rule'], []
    for a, b in runs(lengths >= 8, 12):
        long = int(np.median(lengths[a:b]))
        count = max(1, round(long * 4 / LABEL_STEP))
        start, end = float(at[a]) - 0.1, float(at[b - 1]) + 0.1
        typed = [strip for t, strip in seen['strips'] if start + 0.3 + count * 0.045 <= t <= end - 0.35]
        text, sure = read_label(np.mean(np.stack(typed), axis=0), count) if len(typed) else ('', 0.0)
        found.append({'start': round(max(0.0, start), 2), 'end': round(end, 2), 'text': text, 'sure': round(sure, 2)})
    return found


def read_label(strip: np.ndarray, count: int) -> tuple[str, float]:
    """The text of a label from its strip (averaged over its time on screen): (text, how sure, 0 to 1)."""
    known = _letters()
    if known is None:
        return '', 0.0
    names, inks = known
    strip = cv2.copyMakeBorder(strip.astype(np.float32), 4, 4, 0, 0, cv2.BORDER_REPLICATE)
    high, best, shifts = strip.shape[0], ('', -1.0), range(-2, 4)
    lefts = [round(LABEL_X - STRIP_X + shift + n * LABEL_PITCH) for n in range(count) for shift in shifts]
    count = sum(left + 23 <= strip.shape[1] for left in lefts) // len(shifts)
    pieces = np.stack([strip[:, left:left + 23] for left in lefts[:count * len(shifts)]])
    lit = np.percentile(pieces[:, 6:-6], 98, axis=(1, 2))
    cells = _normal(pieces)
    for top in (-2, -1, 0, 1, 2):  # Where the line sits, to the pixel: the same for every letter.
        score = cells @ _normal(inks[:, BASELINE - 4 + top:BASELINE - 4 + top + high]).T
        text, scores = [], []
        for n in range(count):
            mine = score[n * len(shifts):(n + 1) * len(shifts)]
            shift, pick = np.unravel_index(int(mine.argmax()), mine.shape)
            blank = lit[n * len(shifts) + shift] < 150 or mine[shift, pick] < 0.5
            text.append(' ' if blank else names[pick])
            if not blank:
                scores.append(float(mine[shift, pick]))
        mean = float(np.mean(scores)) if scores else 0.0
        if mean > best[1]:
            best = (''.join(text), mean)
    return re.sub(r'\s+', ' ', best[0]).strip(), max(0.0, best[1])


# ----- sound -----------------------------------------------------------------------------------------------------

_SUMMARY = {'lufs': r'I:\s*(-?[\d.]+|-inf) LUFS', 'range': r'LRA:\s*(-?[\d.]+) LU', 'true_peak': r'Peak:\s*(-?[\d.]+|-inf) dBFS'}


def sound(video) -> dict | None:
    """The finished sound: loudness, range, true peak (EBU R128), silences, and a mono copy at 24 kHz as 'audio'."""
    command = [executable('ffmpeg'), '-hide_banner', '-nostats', '-nostdin', '-threads', '2', '-i', str(video), '-vn', '-af',
               'silencedetect=n=-70dB:d=0.5,ebur128=framelog=quiet:peak=true,pan=mono|c0=0.5*c0+0.5*c1,'
               f'aresample={AUDIO_RATE}', '-f', 's16le', '-']
    done = subprocess.run(command, capture_output=True, creationflags=WINDOWLESS)
    log = done.stderr.decode('utf-8', 'replace')
    audio = np.frombuffer(done.stdout[:len(done.stdout) // 2 * 2], np.int16).astype(np.float32) / 32768
    if done.returncode or not len(audio):
        return None
    summary, out = log[log.rfind('Summary:'):], {'audio': audio}
    for name, pattern in _SUMMARY.items():
        match = re.search(pattern, summary)
        out[name] = None if not match else -70.0 if match.group(1) == '-inf' else float(match.group(1))
    starts = [float(v) for v in re.findall(r'silence_start:\s*(-?[\d.]+)', log)]
    ends = [float(v) for v in re.findall(r'silence_end:\s*(-?[\d.]+)', log)] + [len(audio) / AUDIO_RATE]
    out['silent'] = [(round(a, 2), round(b, 2)) for a, b in zip(starts, ends)]
    return out


def _shaped(audio: np.ndarray, gain) -> np.ndarray:
    """The audio with gain(frequency) applied (no shift in time)."""
    size = cv2.getOptimalDFTSize(len(audio) + AUDIO_RATE)
    spectrum = np.fft.rfft(audio, size)
    # The gain is worked out every half hertz and read off in between: at every frequency of a 20-minute sound it took 1.5 GB.
    grid = np.arange(0, AUDIO_RATE / 2 + 1, 0.5)
    spectrum *= np.interp(np.arange(len(spectrum)) * (AUDIO_RATE / size), grid, gain(grid)).astype(np.float32)
    return np.fft.irfft(spectrum, size)[:len(audio)].astype(np.float32)


def through_phone(audio: np.ndarray, hz: float = 200.0) -> np.ndarray:
    """What a phone's speaker plays of it: a two-pole high-pass at hz."""
    return _shaped(audio, lambda f: 1 / np.sqrt(1 + (hz / np.maximum(f, 1e-3)) ** 4))


def k_weighted(audio: np.ndarray) -> np.ndarray:
    """The ear's weighting of ITU-R BS.1770 (its two filters at 48 kHz, read off at our frequencies)."""
    def gain(f):
        z = np.exp(-2j * np.pi * f / 48000)
        shelf = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z ** 2) / (1 - 1.69065929318241 * z + 0.73248077421585 * z ** 2)
        high = (1 - 2 * z + z ** 2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z ** 2)
        return np.abs(shelf * high)
    return _shaped(audio, gain)


def level(audio: np.ndarray, start: float, end: float) -> float:
    """dBFS (rms) between two times; -100 for nothing."""
    piece = audio[max(0, round(start * AUDIO_RATE)):max(0, round(end * AUDIO_RATE))]
    return 10 * math.log10(float(np.mean(piece.astype(np.float64) ** 2)) + 1e-10) if len(piece) else -100.0
