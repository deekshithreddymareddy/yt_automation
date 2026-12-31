"""The channel's presenter and the studio edit around him.

The presenter is a masked man in a black-and-red studio: a set of photo-style poses made once (imagegen.py)
that share the same head and studio to the pixel, so he is the same man in every video. He explains with his
hands (the pose changes as he makes each point), fills the screen at key moments and sits in a corner window
while pictures or clips play. His mouth is hidden, so the voice never has to match moving lips.

Everything is drawn here, frame by frame, and piped to FFmpeg, which adds the text and encodes.
"""
from __future__ import annotations

import functools
import logging
import math
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

from footage import FPS, snap
from local_runtime import ROOT, executable

ASSETS = ROOT / 'assets' / 'presenter'
POSES = ('rest', 'open', 'wide', 'palms', 'fists', 'thumbs')
TALKING = ('open', 'wide', 'palms', 'fists', 'open', 'thumbs', 'wide', 'palms')  # The order of his gestures.
WIDTH, HEIGHT = 1920, 1080
RED = (45, 24, 224)  # BGR: the studio's neon red.
POSE_FADE = 0.2  # Seconds for one pose to become the next: quick, like a hand moving.
GESTURE_MIN, GESTURE_MAX = 1.5, 3.0  # He changes gesture this often while he talks.
MOVE = 0.4  # Seconds for him to shrink into his corner, or to come back.
CORNER = (1456, 794, 416, 234)  # x, y, width, height of his corner window.
CORNER_ZOOM = 1.15  # In the corner the camera is closer, so he still reads on a phone.
TIMESCALE = '15360'


def presenter_ready(folder: Path = ASSETS) -> bool:
    return all((Path(folder) / f'{name}.png').is_file() for name in POSES)


def ease(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3 - 2 * value)


def gesture_beats(words: list[dict], duration: float) -> list[tuple[float, str]]:
    """When he changes pose: at the start of a sentence or clause, every 1.5 to 3 seconds while he talks,
    and back to resting hands in any pause longer than a second."""
    beats, last, turn = [(0.0, 'rest')], -10.0, 0
    for index, word in enumerate(words):
        start = float(word['start'])
        before = words[index - 1] if index else None
        gap = start - float(before['end']) if before else 9.0
        clause = before is None or str(before.get('word', '')).rstrip('"\')')[-1:] in '.,!?;:'
        if before and gap > 1.0 and beats[-1][1] != 'rest':
            beats.append((float(before['end']) + 0.25, 'rest'))
            last = -10.0
        waited = start - last
        if (clause and waited >= GESTURE_MIN) or waited >= GESTURE_MAX:
            beats.append((max(0.0, start - 0.08), TALKING[turn % len(TALKING)]))
            last, turn = start, turn + 1
    if words:
        beats.append((min(duration, float(words[-1]['end']) + 0.3), 'rest'))
    return beats


@functools.lru_cache(maxsize=2)
def poses(folder: Path = ASSETS) -> tuple[dict, dict]:
    """His poses, at screen size and at corner size. Read once: every chapter draws from the same pictures."""
    if not presenter_ready(folder):
        raise RuntimeError('The presenter is not installed (assets/presenter).')
    large, small = {}, {}
    for name in POSES:
        picture = cv2.imread(str(Path(folder) / f'{name}.png'), cv2.IMREAD_COLOR)
        # A little larger than the screen, so the slow camera drift never shows an edge.
        big = cv2.resize(picture, (2112, 1188), interpolation=cv2.INTER_LANCZOS4)
        soft = cv2.GaussianBlur(big, (0, 0), 1.6)
        large[name] = cv2.addWeighted(big, 1.35, soft, -0.35, 0)
        small[name] = cv2.resize(large[name], (1056, 594), interpolation=cv2.INTER_AREA)
    return large, small


class Stage:
    """Draws the presenter at any moment of a video."""

    def __init__(self, beats: list[tuple[float, str]], folder: Path = ASSETS):
        self.beats = sorted(beats)
        self.large, self.small = poses(Path(folder))

    def pose(self, at: float) -> tuple[str, str, float]:
        """The pose before, the pose now, and how far the change has gone (0 to 1)."""
        index = 0
        for number, (start, _) in enumerate(self.beats):
            if start <= at:
                index = number
        now = self.beats[index][1]
        before = self.beats[index - 1][1] if index else now
        return before, now, ease((at - self.beats[index][0]) / POSE_FADE)

    def draw(self, at: float, size: tuple[int, int], zoom: float = 1.0) -> np.ndarray:
        """He at time at, in a picture of size. The camera breathes: a slow push and a slight hand-held sway."""
        width, height = size
        shown = self.large if width > 1056 else self.small
        before, now, mix = self.pose(at)
        source = shown[now]
        if mix < 1.0 and before != now:
            source = cv2.addWeighted(shown[before], 1.0 - mix, source, mix, 0)
        full_height, full_width = source.shape[:2]
        scale = width / full_width * 1.1 * zoom * (1.0 + 0.012 * math.sin(2 * math.pi * at / 11.0))
        sway_x = full_width * 0.0022 * math.sin(2 * math.pi * at / 7.3)
        sway_y = full_height * 0.0026 * math.sin(2 * math.pi * at / 5.9 + 1.3)
        # A closer camera is aimed a little higher: at the mask and the hands, not the desk.
        centre_x = full_width / 2 + sway_x
        centre_y = full_height * (0.5 - 0.05 * (zoom - 1.0)) + sway_y
        matrix = np.float32([[scale, 0, width / 2 - scale * centre_x], [0, scale, height / 2 - scale * centre_y]])
        return cv2.warpAffine(source, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def place(self, frame: np.ndarray, at: float, amount: float, zoom: float = 1.0) -> None:
        """Put him on frame: amount 1 fills the screen, 0 is the corner window, between is on the way. zoom is how close
        the camera is at full screen (a shot's 'zoom': two sizes in turn, youtuber/host_plan.py)."""
        if amount >= 0.999:
            frame[:] = self.draw(at, (WIDTH, HEIGHT), zoom)
            return
        glide = ease(amount)
        x, y, width, height = (round(corner + (full - corner) * glide)
                               for corner, full in zip(CORNER, (0, 0, WIDTH, HEIGHT)))
        width, height = max(2, width - width % 2), max(2, height - height % 2)
        view = self.draw(at, (width, height), CORNER_ZOOM + (zoom - CORNER_ZOOM) * glide)
        radius = round(22 * (1 - glide))
        edge = max(1, round(4 * (1 - glide)))
        # A soft shadow, a red frame and rounded corners, drawn at double size for clean edges.
        pad = 24
        patch = frame[max(0, y - pad):y + height + pad, max(0, x - pad):x + width + pad]
        left, top = x - max(0, x - pad), y - max(0, y - pad)
        shape = (patch.shape[0] * 2, patch.shape[1] * 2)
        outer, inner = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
        _round(outer, (left - edge) * 2, (top - edge) * 2, (width + 2 * edge) * 2, (height + 2 * edge) * 2, (radius + edge) * 2)
        _round(inner, left * 2, top * 2, width * 2, height * 2, radius * 2)
        size = (patch.shape[1], patch.shape[0])
        outer = cv2.resize(outer, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        inner = cv2.resize(inner, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        shadow = cv2.GaussianBlur(outer, (0, 0), 9) * 0.55 * (1 - glide)
        mixed = patch.astype(np.float32) * (1 - shadow[..., None])
        mixed = mixed * (1 - outer[..., None]) + np.float32(RED) * outer[..., None]
        canvas = np.zeros_like(patch)
        canvas[top:top + height, left:left + width] = view[:patch.shape[0] - top, :patch.shape[1] - left]
        mixed = mixed * (1 - inner[..., None]) + canvas.astype(np.float32) * inner[..., None]
        patch[:] = np.clip(mixed, 0, 255).astype(np.uint8)


# ----- the filmed host -----------------------------------------------------------------------------------
# The host is short video clips made once on this PC (hostgen.py) from one photograph: in each he really moves
# (gestures, nods, leans, breathes) and every clip starts and ends on that same photograph, so any two clips
# join without a jump. 'talk' clips play while he speaks, 'idle' clips in the pauses.

HOST = ROOT / 'assets' / 'host'
HOST_CLIPS = HOST / 'clips'
# In a fear story he is a grave narrator: counting on his fingers and drawing shapes in the air are teaching
# moves, and a nod reads as cheerful agreement, so those clips are left out. The slow lean and still breathing
# fit the mood and are picked more often.
FEAR_EXCLUDE = ('talk-count', 'talk-shape', 'idle-nod')
FEAR_FAVOUR = ('talk-lean', 'idle-breathe')
FAVOUR_WEIGHT = 3.0  # A favoured clip is this many times as likely as each other clip.
COLD_OPEN = 12.0  # Seconds of a fear video's cold open he can be kept out of (FEAR_HOST_FROM_START=0).


def host_clips(folder: Path | None = None, exclude=()) -> dict[str, list[Path]]:
    """The finished clips by kind: talk-*.mp4 and idle-*.mp4, without the ones named in exclude (by stem)."""
    folder = HOST_CLIPS if folder is None else folder
    found = {'talk': sorted(Path(folder).glob('talk-*.mp4')), 'idle': sorted(Path(folder).glob('idle-*.mp4'))}
    left_out = set(exclude)
    if left_out:
        found = {kind: [path for path in paths if path.stem not in left_out] for kind, paths in found.items()}
    return found


def host_from_start() -> bool:
    """FEAR_HOST_FROM_START: 0 (the default) keeps him off a fear video's cold open, which is pictures only; 1 shows
    him from 0:00. The review of the Mary Celeste rehearsal found its first 6 s a static man at a desk, the part of
    the video that decides whether viewers stay; the cold open now opens on the story's own pictures."""
    return os.environ.get('FEAR_HOST_FROM_START', '0').strip() == '1'


def host_hidden_until(genre: str = 'explainer', first: bool = True) -> float:
    """Until when he stays off screen in a chapter: the cold open of a fear video's first chapter when
    FEAR_HOST_FROM_START=0, otherwise never (0)."""
    return COLD_OPEN if genre == 'fear' and first and not host_from_start() else 0.0


def host_ready(folder: Path | None = None) -> bool:
    clips = host_clips(folder)
    return len(clips['talk']) >= 3 and bool(clips['idle'])


def clip_length(path: Path) -> float:
    video = cv2.VideoCapture(str(path))
    try:
        frames, rate = video.get(cv2.CAP_PROP_FRAME_COUNT), video.get(cv2.CAP_PROP_FPS) or FPS
        return float(frames / rate) if frames > 0 else 0.0
    finally:
        video.release()


@functools.lru_cache(maxsize=64)
def _length(path: str) -> float:
    return clip_length(Path(path))


def host_schedule(words: list[dict], duration: float, *, seed: int = 0, folder: Path | None = None,
                  genre: str = 'explainer') -> list[tuple[float, str]]:
    """Which clip plays when, back to back from 0 to duration: (start, file).

    A clip is a talking one when he speaks for most of its length, an idle one otherwise. The same clip never
    plays twice in a row, and the order changes from chapter to chapter (seed). In fear the FEAR_EXCLUDE clips
    never play and the FEAR_FAVOUR ones are picked more often.
    """
    fear = genre == 'fear'
    clips = host_clips(folder, exclude=FEAR_EXCLUDE if fear else ())
    if fear:
        # A set whose only clips of one kind were left out lends the other kind, rather than bring one back.
        clips = {'talk': clips['talk'] or clips['idle'], 'idle': clips['idle'] or clips['talk']}
    if not clips['talk'] or not clips['idle']:
        raise RuntimeError('The host clips are not installed (assets/host/clips).')
    rng = np.random.default_rng(seed)
    spoken = [(float(word['start']), float(word['end'])) for word in words]

    def talking(start: float, end: float) -> float:
        busy = sum(max(0.0, min(end, b) - max(start, a)) for a, b in spoken)
        return busy / max(1e-6, end - start)

    plan, at, last = [], 0.0, None
    while at < duration - 0.05:
        guess = float(np.mean([_length(str(path)) for path in clips['talk']]))
        kind = 'talk' if talking(at, at + guess) >= 0.45 else 'idle'
        choices = [path for path in clips[kind] if str(path) != last] or clips[kind]
        if fear:
            weights = np.array([FAVOUR_WEIGHT if Path(path).stem in FEAR_FAVOUR else 1.0 for path in choices])
            path = str(choices[int(rng.choice(len(choices), p=weights / weights.sum()))])
        else:
            path = str(choices[int(rng.integers(len(choices)))])
        plan.append((round(at, 4), path))
        at += max(0.5, _length(path))
        last = path
    return plan


class HostStage(Stage):
    """Like Stage, but the host is filmed: his clips play in turn, read frame by frame."""

    def __init__(self, schedule: list[tuple[float, str]]):
        self.schedule = sorted(schedule)
        self.video, self.opened, self.read, self.frame_now, self.rate = None, None, 0, None, FPS

    def _frame(self, at: float) -> np.ndarray:
        index = max(number for number, (start, _) in enumerate(self.schedule) if start <= at + 1e-6) if self.schedule else 0
        start, path = self.schedule[index]
        if self.opened != index:
            if self.video is not None:
                self.video.release()
            self.video = cv2.VideoCapture(path)
            self.rate = self.video.get(cv2.CAP_PROP_FPS) or FPS
            self.opened, self.read, self.frame_now = index, 0, None
        wanted = int((at - start) * self.rate + 1e-6) + 1
        while self.read < wanted:
            good, picture = self.video.read()
            if not good:
                break  # Its last frame is held: the photograph every clip ends on.
            self.read, self.frame_now = self.read + 1, picture
        if self.frame_now is None:
            raise RuntimeError(f'Unreadable host clip: {path}')
        return self.frame_now

    def draw(self, at: float, size: tuple[int, int], zoom: float = 1.0) -> np.ndarray:
        width, height = size
        source = self._frame(at)
        full_height, full_width = source.shape[:2]
        scale = max(width / full_width, height / full_height) * zoom
        # A closer camera is aimed a little higher: at his eyes and hands, not the desk.
        centre_x, centre_y = full_width / 2, full_height * (0.5 - 0.06 * (zoom - 1.0))
        matrix = np.float32([[scale, 0, width / 2 - scale * centre_x], [0, scale, height / 2 - scale * centre_y]])
        return cv2.warpAffine(source, matrix, (width, height), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

    def close(self) -> None:
        if self.video is not None:
            self.video.release()
            self.video = None


def host_thumbnail(output: Path, folder: Path | None = None) -> Path:
    """The thumbnail's background: the host's photograph, moved right so the left is free for the words."""
    picture = cv2.imread(str(Path(HOST if folder is None else folder) / 'master.png'), cv2.IMREAD_COLOR)
    if picture is None:
        raise RuntimeError('The host photograph is missing (assets/host/master.png).')
    height, width = picture.shape[:2]
    scale = 1280 / width * 1.12
    matrix = np.float32([[scale, 0, 1280 * 0.66 - scale * width / 2], [0, scale, 360 - scale * height * 0.47]])
    cv2.imwrite(str(output), cv2.warpAffine(picture, matrix, (1280, 720), flags=cv2.INTER_AREA,
                                            borderMode=cv2.BORDER_REFLECT))
    return output


def _round(mask: np.ndarray, x: int, y: int, width: int, height: int, radius: int) -> None:
    radius = max(0, min(radius, width // 2, height // 2))
    cv2.rectangle(mask, (x + radius, y), (x + width - radius, y + height), 255, -1)
    cv2.rectangle(mask, (x, y + radius), (x + width, y + height - radius), 255, -1)
    for cx, cy in ((x + radius, y + radius), (x + width - radius, y + radius),
                   (x + radius, y + height - radius), (x + width - radius, y + height - radius)):
        cv2.circle(mask, (cx, cy), radius, 255, -1, cv2.LINE_AA)


# ----- what plays behind him ---------------------------------------------------------------------------

# (zoom from, zoom to, pan x from, pan x to, pan y from, pan y to): pans are shares of the spare picture.
MOVES = ((1.0, 1.09, 0.5, 0.5, 0.5, 0.42), (1.09, 1.0, 0.4, 0.6, 0.5, 0.5), (1.02, 1.1, 0.7, 0.3, 0.5, 0.5),
         (1.1, 1.02, 0.5, 0.5, 0.35, 0.6), (1.0, 1.08, 0.3, 0.6, 0.6, 0.45), (1.08, 1.0, 0.6, 0.4, 0.4, 0.55))


# A fear video's painted stills get their levels set before the grade (stretch_levels): the Mary Celeste rehearsal
# had 20 of 29 pictures with p99 luma under 120 and 10 spanning under 60 code values (flat foggy mid-grey, samey and
# muddy on a phone). The darkest 0.5% goes to LEVELS_BLACK and the brightest 0.5% toward LEVELS_WHITE, at most
# LEVELS_GAIN times the contrast; a picture whose highlights already reach LEVELS_SKIP is left alone.
LEVELS_BLACK, LEVELS_WHITE, LEVELS_GAIN, LEVELS_SKIP = 4.0, 215.0, 2.2, 180.0
LEVELS_FLAT = 12.0  # A picture spanning fewer code values than this is one flat colour: left alone.
# The stretch never makes a still brighter on average than it was or than LEVELS_MEAN, whichever is higher: a
# mid-tone gamma takes the mean back down and keeps the new blacks and highlights. In the gate-2 rehearsal the
# plain stretch turned four pale, hazy pictures (mean luma 76-123) into bright daylight (mean 129-156), the opening
# shot among them; a dark one (mean under LEVELS_MEAN) is still lifted as before.
LEVELS_MEAN = 72.0


def stretch_levels(picture: np.ndarray) -> np.ndarray:
    """picture (BGR, uint8) with its black and white points set (LEVELS_*): one gain for all three channels, so the
    colours keep their hue. Unchanged when it already has highlights or needs no stretch."""
    gray = cv2.cvtColor(cv2.resize(picture, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    low, high = (float(value) for value in np.percentile(gray, (0.5, 99.5)))
    if high >= LEVELS_SKIP or high - low < LEVELS_FLAT:
        return picture  # Highlights already, or one flat colour (stretching it would only make it black).
    gain = min(LEVELS_GAIN, (LEVELS_WHITE - LEVELS_BLACK) / max(1.0, high - low))
    if gain <= 1.02 and low <= LEVELS_BLACK + 4:
        return picture
    lut = np.clip((np.arange(256, dtype=np.float32) - low) * gain + LEVELS_BLACK, 0, 255)
    limit = max(float(gray.mean()), LEVELS_MEAN)
    if float(lut[gray].mean()) > limit + 1.0:
        lo, hi = 1.0, 4.0  # The gamma that brings the stretched mean back to limit, by halving.
        for _ in range(24):
            gamma = (lo + hi) / 2
            if float((255.0 * (lut[gray] / 255.0) ** gamma).mean()) > limit:
                lo = gamma
            else:
                hi = gamma
        lut = 255.0 * (lut / 255.0) ** hi
    return cv2.LUT(picture, lut.astype(np.uint8))


class Still:
    """A picture filmed by a slowly moving camera, at true sub-pixel steps so it never judders. levels sets its
    black and white points first (stretch_levels: a fear video's painted stills)."""

    def __init__(self, path: str, move: int, seconds: float, levels: bool = False, tight: bool = False):
        picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if picture is None:
            raise RuntimeError(f'Unreadable picture: {path}')
        if levels:
            picture = stretch_levels(picture)
        if tight:  # A closer look at the same picture (cap_holds): its middle.
            height, width = picture.shape[:2]
            picture = picture[round(height * 0.17):round(height * 0.83), round(width * 0.17):round(width * 0.83)]
        height, width = picture.shape[:2]
        scale = max(2304 / width, 1296 / height)  # 1.2 times the screen: room for the camera to travel.
        picture = cv2.resize(picture, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LANCZOS4)
        soft = cv2.GaussianBlur(picture, (0, 0), 1.4)
        self.picture = cv2.addWeighted(picture, 1.3, soft, -0.3, 0)
        self.move = MOVES[move % len(MOVES)]
        self.seconds = max(0.1, seconds)
        # The longer a picture is held, the further the camera travels; a short one barely moves.
        self.reach = min(1.0, self.seconds / 5.0)

    def frame(self, at: float) -> np.ndarray:
        z0, z1, x0, x1, y0, y1 = self.move
        along = min(1.0, max(0.0, at / self.seconds))
        middle = (z0 + z1) / 2
        zoom = middle + (z0 - middle) * self.reach + (z1 - z0) * self.reach * along
        pan_x = 0.5 + ((x0 - 0.5) + (x1 - x0) * along) * self.reach
        pan_y = 0.5 + ((y0 - 0.5) + (y1 - y0) * along) * self.reach
        height, width = self.picture.shape[:2]
        scale = max(WIDTH / width, HEIGHT / height) * zoom
        spare_x, spare_y = width - WIDTH / scale, height - HEIGHT / scale
        left, top = spare_x * pan_x, spare_y * pan_y
        matrix = np.float32([[scale, 0, -scale * left], [0, scale, -scale * top]])
        return cv2.warpAffine(self.picture, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def close(self) -> None:
        self.picture = None


def _glimpses(film, seconds: float, count: int = 6) -> list[np.ndarray]:
    """A few small pictures from all over a shot, read with a film of its own, which is closed again. [] when it cannot be read."""
    try:
        return [cv2.resize(film.frame(seconds * (number + 0.5) / count), (240, 135), interpolation=cv2.INTER_AREA) for number in range(count)]
    except Exception:  # noqa: BLE001 - the first picture of the shot will do, as it did before
        return []
    finally:
        film.close()


class Clip:
    """A stock clip, read frame by frame and fitted to the screen."""

    def __init__(self, path: str, skip: float = 0.0):
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            raise RuntimeError(f'Unreadable clip: {path}')
        self.rate = self.video.get(cv2.CAP_PROP_FPS) or 30.0
        if skip:
            self.video.set(cv2.CAP_PROP_POS_MSEC, skip * 1000)
        self.first = self.video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        self.read, self.last = 0, None

    def frame(self, at: float) -> np.ndarray:
        wanted = int(at * self.rate) + 1
        while self.read < wanted:
            good, picture = self.video.read()
            if not good:
                break  # The clip is over: its last frame is held.
            self.read, self.last = self.read + 1, picture
        if self.last is None:
            return np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        height, width = self.last.shape[:2]
        scale = max(WIDTH / width, HEIGHT / height)
        if (width, height) != (WIDTH, HEIGHT):
            fitted = cv2.resize(self.last, (math.ceil(width * scale), math.ceil(height * scale)),
                                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            top, left = (fitted.shape[0] - HEIGHT) // 2, (fitted.shape[1] - WIDTH) // 2
            return np.ascontiguousarray(fitted[top:top + HEIGHT, left:left + WIDTH])
        return self.last.copy()

    def close(self) -> None:
        self.video.release()


def presence(shots: list[dict], at: float, index: int) -> float | None:
    """How much of the screen he has at time at: 1 full, 0 in his corner, None when he is out of the picture.
    He glides between the two over the visuals, so a full-screen shot of him is never cut short."""
    shot = shots[index]
    if shot['kind'] == 'presenter':
        return 1.0
    if not shot.get('corner', True):
        return None
    before = shots[index - 1] if index else None
    after = shots[index + 1] if index + 1 < len(shots) else None
    amount = 0.0
    if before is not None and before['kind'] == 'presenter':
        amount = max(amount, 1.0 - (at - shot['start']) / MOVE)
    if after is not None and after['kind'] == 'presenter':
        amount = max(amount, 1.0 - (shot['end'] - at) / MOVE)
    return max(0.0, amount)


def _his_zoom(shots: list[dict], at: float, index: int) -> float:
    """How close his camera is at time at: his own shot's 'zoom', and on the way to or from his corner that of the
    full-screen shot he comes from or goes to, whichever is nearer (between two of his the size never jumps)."""
    shot = shots[index]
    if shot['kind'] == 'presenter':
        return shot.get('zoom', 1.0)
    beside = [(at - shot['start'], shots[index - 1])] if index else []
    beside += [(shot['end'] - at, shots[index + 1])] if index + 1 < len(shots) else []
    his = [(away, row) for away, row in beside if row['kind'] == 'presenter']
    return min(his, key=lambda pair: pair[0])[1].get('zoom', 1.0) if his else 1.0


def studio_shots(plan: dict, lines: list[dict], owners: list[int], pictures: list, *, first: bool, last: bool,
                 hosts: set[int] | None = None, genre: str = 'explainer') -> list[dict]:
    """What is on screen through one chapter, cut on the sentences.

    He fills the screen for the hook (the first chapter's first segment), for each chapter's title and opening
    sentence, and for the goodbye (the last chapter's last segment); every other sentence is its own picture,
    with him in the corner. A sentence whose picture could not be made is his as well.

    plan is plan_chapter's; lines are the narration's sentences (times from the start of the voice), owners the
    segment of each, pictures a file for each sentence (or None). hosts, when given, are the sentences he fills
    the screen for instead of the whole hook segment: a planned opening shows him only at its key moments.

    In a fear video's first chapter with FEAR_HOST_FROM_START=0 the cold open (host_hidden_until) is pictures
    only, with no corner window: a sentence there without a picture keeps the picture before. Only when the cold
    open has no picture at all does he still appear, since the screen cannot be left empty.
    """
    card, duration = plan['card'], plan['duration']
    hidden = host_hidden_until(genre, first)
    segments = sorted(set(owners))
    fear = genre == 'fear'
    his = set()
    for index, owner in enumerate(owners):
        hook = index in hosts if hosts is not None else first and owner == segments[0]
        # A fear video's closing lines stay on their pictures: he has only the last sentence (the sign-off).
        goodbye = last and (index == len(owners) - 1 if fear else owner == segments[-1])
        if hook or goodbye or (card > 0 and index == 0):
            his.add(index)
    shots: list[dict] = []
    for index, line in enumerate(lines):
        start = 0.0 if index == 0 else snap(card + max(0.0, line['start'] - 0.08))
        picture = pictures[index] if index < len(pictures) else None
        quiet = start < hidden
        if quiet and not picture:
            continue  # He is kept off the cold open: the picture before stays (the first one is moved to 0 below).
        if (index in his and not quiet) or not picture:
            if not shots or shots[-1]['kind'] != 'presenter':
                shots.append({'start': start, 'kind': 'presenter'})
            continue
        if shots and start - shots[-1]['start'] < 0.7 and shots[-1]['kind'] != 'presenter':
            continue  # Too short to read: the picture before stays.
        if isinstance(picture, dict):  # A stock clip that passed the fit check.
            shots.append({'start': start, 'kind': 'clip', 'file': picture['file'], 'skip': picture.get('skip', 0.5),
                          'corner': not quiet, 'line': index, 'stock': picture})
            continue
        shots.append({'start': start, 'kind': 'picture', 'file': str(picture), 'move': index, 'corner': not quiet,
                      'line': index})
    if not shots:
        shots = [{'start': 0.0, 'kind': 'presenter'}]
    shots[0]['start'] = 0.0
    tail = float(plan.get('tail') or 0.0)
    if fear and last and tail > 0 and lines:
        # The video's end (end_tail): after the last word the last picture holds full screen, with room for the
        # end-screen elements, instead of a silent man at his desk.
        final = next((shot for shot in reversed(shots) if shot['kind'] == 'picture'), None)
        start = snap(card + float(lines[-1]['end']) + 0.5)
        if final is not None and duration - start >= 2.0 and start > shots[-1]['start']:
            shots.append({'start': start, 'kind': 'picture', 'file': final['file'], 'move': len(lines),
                          'corner': False, 'line': final.get('line', 0), 'tail': True})
    for shot, following in zip(shots, shots[1:] + [None]):
        shot['end'] = following['start'] if following else duration
    return [shot for shot in shots if shot['end'] - shot['start'] > 0.01]


HOLD_CAP = 8.0  # No picture stays on screen longer than about this many seconds (the first real video held two
# for 17 and 19 s): cap_holds cuts away from it.
HOLD_SLACK = 1.0  # A picture this little over the cap is left alone: a cut for one more second reads as a mistake.
HOLD_PART = 2.5  # No part of a cut picture is shorter than this.


def cap_holds(shots: list[dict], windows=(), limit: float = HOLD_CAP) -> list[dict]:
    """The chapter's shots with every picture held longer than about limit seconds cut up: the host takes every
    second part (he is telling the story), and where he is kept off screen (the cold open, the video's end) the
    picture comes back closer ('tight') or, at the end, takes turns with the chapter's other pictures. No cut falls
    inside a chill beat's window (longedit.picture_holds). Stock clips move on their own and are left alone. Returns
    new shots; the input is unchanged."""
    whole: list[dict] = []
    for shot in shots:  # One picture under several sentences in a row is one hold.
        before = whole[-1] if whole else None
        if (before is not None and shot['kind'] == before['kind'] == 'picture' and shot['file'] == before['file']
                and shot.get('corner', True) == before.get('corner', True)
                and not any(row.get(mark) for row in (shot, before) for mark in ('tail', 'chill'))
                and shot['end'] - before['start'] > limit + HOLD_SLACK):
            whole[-1] = {**before, 'end': shot['end']}
        else:
            whole.append(dict(shot))
    shots, out = whole, []
    for place, shot in enumerate(shots):
        shot = dict(shot)
        length = shot['end'] - shot['start']
        if shot['kind'] != 'picture' or length <= limit + HOLD_SLACK:
            out.append(shot)
            continue
        count = max(2, math.ceil(length / limit - 1e-6))
        marks = [shot['start'], *(snap(shot['start'] + length * part / count) for part in range(1, count)), shot['end']]
        for index in range(1, len(marks) - 1):
            for start, end in windows or ():
                if start < marks[index] < end:  # The chill beat's picture is held: cut after it, else before it.
                    marks[index] = snap(end if shot['end'] - end >= HOLD_PART else start)
        marks = sorted(marks)
        cuts = [marks[0]]
        for mark in marks[1:-1]:
            if mark - cuts[-1] >= HOLD_PART and marks[-1] - mark >= HOLD_PART:
                cuts.append(mark)
        cuts.append(marks[-1])
        others = [row for row in shots[:place] if row['kind'] == 'picture' and row['file'] != shot['file']]
        for part, (start, end) in enumerate(zip(cuts, cuts[1:])):
            piece = {**shot, 'start': start, 'end': end}
            if shot.get('tail') and others and part < len(cuts) - 2 and (len(cuts) - part) % 2:
                other = others[-1 - (part // 2) % len(others)]  # The last part is the last picture again.
                piece.update(file=other['file'], line=other.get('line', 0), move=shot.get('move', 0) + part + 1)
            elif part % 2 and shot.get('corner', True):
                piece = {'start': start, 'end': end, 'kind': 'presenter'}
            elif part:
                piece.update(move=shot.get('move', 0) + part + 1, tight=bool(part % 2))
            out.append(piece)
    return out


def thumbnail_picture(output: Path, pose: str = 'palms') -> Path:
    """The thumbnail's background: him on the right of his studio, the left kept dark for the words."""
    large, _ = poses(ASSETS)
    source = large[pose]
    height, width = source.shape[:2]
    scale = 1280 / width * 1.12
    matrix = np.float32([[scale, 0, 1280 * 0.69 - scale * width / 2], [0, scale, 360 - scale * height * 0.47]])
    picture = cv2.warpAffine(source, matrix, (1280, 720), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    cv2.imwrite(str(output), picture)
    return output


def _planned_camera(shot: dict, levels: bool):
    """The camera of a shot that has a move of its own ('camera', youtuber/moves.py), or None: it is filmed as before. A
    move that fails never stops the chapter."""
    if not shot.get('camera'):
        return None
    try:
        from youtuber.moves import camera_for  # Here: moves reads this module.
        return camera_for(shot, levels=levels)
    except Exception:  # noqa: BLE001 - the studio's own move does
        logging.getLogger(__name__).warning('The planned camera failed for %s', shot.get('file'), exc_info=True)
        return None


def render_studio(*, shots: list[dict], beats: list[tuple[float, str]] | None = None, duration: float, output: Path,
                  ass: Path | None = None, progress=None, encoder: str | None = None,
                  schedule: list[tuple[float, str]] | None = None, grade: str | None = None,
                  levels: bool = False) -> dict:
    """Draw the whole video (pictures only, no sound) and encode it.

    shots, in order and without gaps: {'start', 'end', 'kind': 'presenter' | 'picture' | 'clip', 'file',
    'move', 'skip', 'corner'}. The host is filmed when schedule (from host_schedule) is given, else drawn
    from his poses with beats (from gesture_beats). encoder pins the encoder ('h264_nvenc' or 'libx264'), so
    that every chapter of a video matches; otherwise the graphics card is tried first. grade is an FFmpeg filter
    chain (longedit.fear_grade() in fear) applied before the captions, so the captions keep their colours.
    levels sets each still's black and white points before it is filmed (stretch_levels; fear).
    """
    stage = HostStage(schedule) if schedule else Stage(beats or [(0.0, 'rest')])
    frames = round(duration * FPS)
    command = [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
               '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-']
    filters = ([grade] if grade else []) + ([f'ass={Path(ass).name}'] if ass is not None else [])
    # The frames are RGB: without a word about it FFmpeg turns them into video with the old SD formula, while YouTube and
    # every player read HD video with BT.709, so skin and reds came out a little wrong. Said here, and written in the file.
    command += ['-vf', ','.join([*filters, 'scale=out_color_matrix=bt709:out_range=tv', 'format=yuv420p',
                                 'setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv'])]
    tail = ['-pix_fmt', 'yuv420p', '-an', '-r', str(FPS), '-video_track_timescale', TIMESCALE, str(Path(output).name)]
    encoders = (['-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', '19', '-b:v', '0', '-maxrate', '16M',
                 '-bufsize', '32M', '-spatial-aq', '1'], ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19'])
    encoders = [options for options in encoders if encoder in (None, options[1])]
    problem = ''
    for encoder in encoders:
        if isinstance(stage, HostStage):
            stage.close()
            stage.opened = None  # A second attempt starts the clips again from the beginning.
        process = subprocess.Popen(command + encoder + tail, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                   cwd=Path(output).parent, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        source, opened, index, planned = None, -1, 0, False
        leaving = None  # (the shot before's camera, its shot) while a scene's first picture comes up through it ('dissolve').

        def usual(shot: dict, index: int):
            """The studio's own camera for a shot."""
            if shot['kind'] == 'clip':
                return Clip(shot['file'], shot.get('skip', 0.0))
            return Still(shot['file'], shot.get('move', index), shot['end'] - shot['start'], levels=levels,
                         **({'tight': True} if shot.get('tight') else {}))

        try:
            for number in range(frames):
                at = number / FPS
                while index + 1 < len(shots) and at >= shots[index + 1]['start'] - 1e-6:
                    index += 1
                shot = shots[index]
                if shot['kind'] == 'presenter':
                    frame = np.empty((HEIGHT, WIDTH, 3), np.uint8)
                else:
                    if opened != index:
                        if leaving is not None:
                            leaving[0].close()
                            leaving = None
                        if source is not None and shot.get('dissolve') and opened == index - 1:
                            leaving = (source, shots[index - 1])
                        elif source is not None:
                            source.close()
                        source = _planned_camera(shot, levels)
                        planned = source is not None
                        source = source or usual(shot, index)
                        if shot['kind'] == 'clip' and shot.get('night'):
                            from youtuber.scene_look import NightFilm  # Here: scene_look reads this module.
                            source = NightFilm(source, _glimpses(usual(shot, index), shot['end'] - shot['start']))
                        opened = index
                    try:
                        frame = source.frame(at - shot['start'])
                    except Exception:  # noqa: BLE001 - a planned move that breaks on the way: the studio's own from here
                        if not planned:
                            raise
                        logging.getLogger(__name__).warning('The planned camera failed for %s', shot.get('file'), exc_info=True)
                        source.close()
                        source, planned = usual(shot, index), False
                        frame = source.frame(at - shot['start'])
                if leaving is not None:
                    done = (at - shot['start']) / float(shot['dissolve'])
                    if done < 1:
                        try:
                            before = leaving[0].frame(at - leaving[1]['start'])  # It goes on moving as it leaves.
                            frame = cv2.addWeighted(before, 1 - ease(done), frame, ease(done), 0)
                        except Exception:  # noqa: BLE001 - a plain cut, then
                            done = 1
                    if done >= 1:
                        leaving[0].close()
                        leaving = None
                amount = presence(shots, at, index)
                if amount is not None:
                    stage.place(frame, at, amount, _his_zoom(shots, at, index))
                process.stdin.write(frame.tobytes())
                if progress and number % 150 == 0:
                    progress(number / frames)
            process.stdin.close()
            problem = process.stderr.read().decode('utf-8', 'replace')[-2000:]
            if process.wait() == 0:
                return {'file': str(output), 'encoder': encoder[1], 'frames': frames, 'duration': duration,
                        'scenes': len(shots), 'pictures': sum(shot['kind'] == 'picture' for shot in shots)}
        except (BrokenPipeError, OSError):
            problem = process.stderr.read().decode('utf-8', 'replace')[-2000:]
            process.wait()
        finally:
            for camera in (source, leaving[0] if leaving else None):
                if camera is not None:
                    camera.close()
            if process.poll() is None:
                process.kill()
    raise RuntimeError(f'The studio video could not be encoded: {problem}')
