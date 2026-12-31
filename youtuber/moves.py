"""Camera moves with a reason (EDIT_HOOKS.md H7; rules MV1-MV9, HD3, CT8 of EDIT_STYLE.md).

Before: six fixed moves in turn, by sentence number, in, out, in, out, at one speed, and every hold frozen after 5 s.
Here the words choose the move ("alone" pulls out, "walked along" pans, "found" pushes in), the speed follows the kind
of moment, no move comes twice in a row, a short shot is already moving on its first frame and still moving on its
last, and a long hold changes direction at about 4.5 s and settles in its last second.

    plan_moves(shots, lines, style, seed=, state=)        # gives every still (and locked-off clip) its move
    camera = camera_for(shot, levels=)                    # what render_studio opens for a shot, or None: as before
    frame = camera.frame(seconds)                         # 1920x1080 BGR

A move is a plain dict (it is written into shots1.json): {'kind', 'speed' (percent a second), 'seconds', 'framing',
'anchor' [x, y] 0..1, 'second': None or {'kind', 'at', 'speed', 'anchor'}, 'ease', 'why'}. The camera's path is a chain of
windows on the picture, joined in straight lines and rounded at the corners: every window between two that lie inside
the picture lies inside it too, so an edge can never show.
"""
from __future__ import annotations

import functools
import logging
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np

from youtuber.editstyle import get

FPS = 30
WIDTH, HEIGHT = 1920, 1080
KINDS = ('push_in', 'pull_out', 'pan_left', 'pan_right', 'tilt_up', 'tilt_down')
OPPOSITE = {'push_in': 'pull_out', 'pull_out': 'push_in', 'pan_left': 'pan_right', 'pan_right': 'pan_left',
            'tilt_up': 'tilt_down', 'tilt_down': 'tilt_up'}
ROOM = 1.06  # The widest window is this much smaller than the picture: a painting's rim is where its faults are.
LEAST_PIXELS = 960  # A window never shows fewer of the picture's own pixels than this across the screen.
FACE_MODEL = Path(__file__).resolve().parent.parent / 'models' / 'yunet' / 'face_detection_yunet_2023mar.onnx'
PUSH_AGAIN = 2.5  # A push may never follow a push, so it is drawn this much more often than its share where it may.
log = logging.getLogger(__name__)


# ----- choosing ----------------------------------------------------------------------------------------------------

def motive(line: str, style: dict | None) -> list[str]:
    """The moves a line's own words ask for, the clearest first."""
    said = ' ' + re.sub(r'[^a-z]+', ' ', str(line).lower()) + ' '
    words = get(style, 'long.motion.motive', {})
    found = []
    for move in ('pull_out', 'tilt_down', 'tilt_up', 'pan', 'push_in'):
        places = [said.find(f' {word} ') for word in words.get(move, ()) if f' {word} ' in said]
        if places:
            found.append(move)
    return found


def still_move(line: str, last: str | None, seconds: float, style: dict | None, rng: random.Random, *,
               person: bool = False, page: bool = False, dread: bool = False, reveal: bool = False,
               anchor: tuple[float, float] | None = None, face: tuple[float, float] | None = None,
               framing: float = 1.0, keep: str | None = None) -> dict | None:
    """The camera move for one still held `seconds`; None without a style. last is the move before ('push_in'...):
    it is never repeated. person: a real person's photo (a slow sideways drift, never a zoom). page: a push that
    keeps its heading in view. face: where a face is, 0..1: the camera then never pushes in on it, a reveal's slow push
    included. keep is the move the next shot needs (a reveal's push): it is not used up here."""
    if style is None:
        return None
    seconds = max(0.1, float(seconds))
    speeds = get(style, 'long.motion.speed_pct_per_s', {})
    mix = get(style, 'long.motion.mix', {'push_in': 0.5, 'pull_out': 0.22, 'pan': 0.17, 'tilt': 0.11})
    why = 'mix'

    def sideways() -> str:
        choices = [kind for kind in ('pan_left', 'pan_right') if kind not in (last, keep)] or ['pan_left']
        return choices[0] if len(choices) == 1 else rng.choice(choices)

    if person:
        kind, why = sideways(), 'person'
    elif page:
        kind, why = ('push_in' if last != 'push_in' else 'tilt_down'), 'page'
    elif reveal and face:
        kind, why = 'pull_out' if last != 'pull_out' else sideways(), 'reveal'
    elif reveal and last != 'push_in':
        kind, why = 'push_in', 'reveal'  # Slowly toward the thing named (RV4).
    else:
        kind = None
        for wish in motive(line, style):
            wish = sideways() if wish == 'pan' else wish
            if wish not in (last, keep) and not (wish == 'push_in' and face):
                kind, why = wish, 'words'
                break
        if kind is None:
            pool = {'push_in': PUSH_AGAIN * mix.get('push_in', 0.5), 'pull_out': mix.get('pull_out', 0.22), 'pan_left': mix.get('pan', 0.17) / 2,
                    'pan_right': mix.get('pan', 0.17) / 2, 'tilt_up': mix.get('tilt', 0.11) / 2, 'tilt_down': mix.get('tilt', 0.11) / 2}
            pool.pop(last, None)
            pool.pop(keep, None)
            if face:
                pool.pop('push_in', None)
            kind = rng.choices(list(pool), list(pool.values()))[0]
    flat = kind.startswith(('pan', 'tilt'))
    if person:
        low, high = speeds.get('real_person', [0.4, 0.8])
    elif dread or reveal:
        low, high = speeds.get('dread', [0.5, 1.0])
        if flat:
            low, high = 1.0, 1.8  # Sideways the same drift needs more of the frame to be seen at all.
    elif flat:
        low, high = get(style, 'long.motion.pan_pct_width_per_s', [2, 5])
        high = low + (high - low) * 0.5
    elif seconds < 3:
        low, high = speeds.get('short_shot_under_3s', [2.0, 3.0])
    else:
        low, high = speeds.get('ordinary', [1.0, 1.8])
    speed = min(rng.uniform(low, high), float(speeds.get('max', 4.0)))
    most = float(get(style, 'long.motion.pan_total_pct_width_max', 20)) if flat else 15.0
    speed = min(speed, most / seconds)
    if anchor is None:  # The thirds point away from a face, or any of the four.
        spots = [(x, y) for x in (0.34, 0.66) for y in (0.38, 0.62)]
        anchor = max(spots, key=lambda spot: math.dist(spot, face)) if face else rng.choice(spots)
    if page:
        anchor = (0.5, 0.1)  # The heading stays on the screen as the camera comes closer.
    easing = get(style, 'long.motion.easing', {})
    move = {'kind': kind, 'speed': round(speed, 3), 'seconds': round(seconds, 3), 'framing': round(float(framing), 3),
            'anchor': [round(float(value), 3) for value in anchor], 'second': None, 'why': why,
            'ease': 'out' if seconds >= 6.0 else 'none', 'settle': float(easing.get('settle_last_s', 1.0))}
    turn = float(get(style, 'long.motion.long_hold_second_stage_at_s', 4.5))
    if seconds > 6.0 and not person:
        at = turn if seconds < 8.5 else seconds * 0.52  # Something changes every 4-5 s, also in a 10 s hold (HD3).
        if kind == 'push_in':
            other = rng.choice(('pan_left', 'pan_right', 'tilt_up', 'tilt_down'))
        elif kind == 'pull_out':
            other = rng.choice(('pan_left', 'pan_right'))
        else:
            other = 'pull_out' if face else 'push_in'
        if page:
            other = 'tilt_down' if kind == 'push_in' else 'push_in'
        flat = other.startswith(('pan', 'tilt'))
        slow = (0.45 if flat else 0.6) if dread or reveal else 1.0  # The turn never quickens a quiet moment.
        move['second'] = {'kind': other, 'at': round(at, 3),
                          'speed': round((rng.uniform(1.5, 2.4) if flat else rng.uniform(0.9, 1.5)) * slow, 3),
                          'anchor': [round(1.0 - move['anchor'][0], 3), move['anchor'][1]]}
        if page:
            move['second']['speed'] = 0.6  # Barely on down the page: it is being read.
    return move


# ----- the path ----------------------------------------------------------------------------------------------------

def _inside(window, width: float, height: float):
    """The window (left, top, wide) moved, and shrunk if need be, so that it lies in the picture."""
    left, top, wide = window
    wide = min(wide, width, height * WIDTH / HEIGHT)
    tall = wide * HEIGHT / WIDTH
    return (min(max(0.0, left), width - wide), min(max(0.0, top), height - tall), wide)


def _zoomed(window, factor: float, anchor, width: float, height: float):
    """The window made `factor` times tighter around the anchor: that spot stays where it is on the screen."""
    left, top, wide = window
    tall = wide * HEIGHT / WIDTH
    x, y = anchor[0] * width, anchor[1] * height
    across, down = min(1.0, max(0.0, (x - left) / wide)), min(1.0, max(0.0, (y - top) / tall))
    new = wide / factor
    return _inside((left + (wide - new) * across, top + (tall - new * HEIGHT / WIDTH) * down, new), width, height)


def _shifted(window, kind: str, share: float, width: float, height: float):
    left, top, wide = window
    step = wide * share
    dx, dy = {'pan_left': (-1, 0), 'pan_right': (1, 0), 'tilt_up': (0, -1), 'tilt_down': (0, 1)}[kind]
    return _inside((left + dx * step, top + dy * step, wide), width, height)


def camera_path(move: dict, seconds: float, width: float, height: float, *, room: float = ROOM) -> np.ndarray:
    """The camera's window on a picture of width x height for every frame: rows of (left, top, wide), in picture
    pixels. One more row than the shot has frames."""
    seconds = max(1, round(float(seconds) * FPS)) / FPS
    full = min(width, height * WIDTH / HEIGHT)
    framing = max(1.0, float(move.get('framing', 1.0)))
    kind, anchor, second = move['kind'], tuple(move['anchor']), move.get('second')
    turn = min(float(second['at']), seconds - 1.0) if second else seconds
    first = float(move['speed']) / 100 * turn
    later = float(second['speed']) / 100 * (seconds - turn) if second else 0.0
    # How much tighter than the picture the camera starts: the framing, and room for a sideways move to travel in.
    slack = 1.0
    for name, share in ((kind, first), (second['kind'] if second else '', later)):
        if name.startswith('pan'):
            slack = max(slack, 1.0 + share)
        elif name.startswith('tilt'):
            slack = max(slack, 1.0 + share * WIDTH / HEIGHT)
    # A picture wider or taller than the screen gives that room for nothing.
    spare_x, spare_y = width / full, height / (full * HEIGHT / WIDTH)
    if kind.startswith('pan') or (second and second['kind'].startswith('pan')):
        slack = max(1.0, slack / spare_x)
    elif slack > 1.0:
        slack = max(1.0, slack / spare_y)
    wide = full / max(room if framing == 1.0 else 1.0, framing, framing * slack)
    closer = 1.0 + sum(share for name, share, in ((kind, first), (second['kind'] if second else '', later)) if name in ('push_in', 'pull_out'))
    least = LEAST_PIXELS if full >= 1200 else full * 0.7
    wide = max(wide, min(full, least * closer))
    tall = wide * HEIGHT / WIDTH
    aim = (width / 2, height / 2) if framing == 1.0 else (anchor[0] * width, anchor[1] * height)
    start = _inside((aim[0] - wide / 2, aim[1] - tall / 2, wide), width, height)
    stages = [(kind, first, anchor, turn)]
    if second:
        stages.append((second['kind'], later, tuple(second['anchor']), seconds - turn))
    # A sideways move starts away from where it goes, so that it has the way to travel.
    for name, share, _, _ in stages:
        if name.startswith(('pan', 'tilt')) and share:
            start = _shifted(start, OPPOSITE[name], share / 2 if len(stages) == 1 or name != kind else share, width, height)
    points, times, window = [start], [0.0], start
    for name, share, spot, lasts in stages:
        if name == 'push_in':
            window = _zoomed(window, 1.0 + share, spot, width, height)
        elif name == 'pull_out':
            if len(points) == 1:  # Begin close on the spot and end on the wider window.
                window = points[0]
                points[0] = _zoomed(window, 1.0 + share, spot, width, height)
            else:
                window = _zoomed(window, 1.0 / (1.0 + share), spot, width, height)
        else:
            window = _shifted(window, name, share, width, height)
        points.append(window)
        times.append(times[-1] + lasts)
    count = round(seconds * FPS) + 1
    at = np.minimum(np.arange(count) / FPS, seconds)
    if move.get('ease') == 'out':
        # Constant speed until the last second, then slower and slower: it settles, and does not stop dead.
        settle = min(float(move.get('settle', 1.0)), seconds / 3)
        pace = np.where(at > seconds - settle, 0.12 + 0.88 * (0.5 + 0.5 * np.cos(np.pi * np.clip((at - seconds + settle) / settle, 0, 1))), 1.0)
        gone = np.concatenate([[0.0], np.cumsum((pace[1:] + pace[:-1]) / 2)])
        at = gone / gone[-1] * seconds
    path = np.stack([np.interp(at, times, [point[axis] for point in points]) for axis in range(3)], axis=1)
    if len(stages) > 1:  # The turn is a curve of about 1.2 s, not a corner.
        half = round(0.6 * FPS)
        kernel = np.hanning(2 * half + 3)[1:-1]
        kernel /= kernel.sum()
        before = path[0] - (path[1] - path[0]) * np.arange(half, 0, -1)[:, None]
        after = path[-1] + (path[-1] - path[-2]) * np.arange(1, half + 1)[:, None]
        longer = np.concatenate([before, path, after])
        path = np.stack([np.convolve(longer[:, axis], kernel, 'valid') for axis in range(3)], axis=1)
    path[:, 2] = np.minimum(path[:, 2], full)
    path[:, 0] = np.clip(path[:, 0], 0, width - path[:, 2])
    path[:, 1] = np.clip(path[:, 1], 0, height - path[:, 2] * HEIGHT / WIDTH)
    return path


# ----- filming -----------------------------------------------------------------------------------------------------

def read_picture(path) -> np.ndarray:
    """A picture file as BGR, also from a folder whose name has letters OpenCV cannot open."""
    picture = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        raise RuntimeError(f'Unreadable picture: {path}')
    return picture


def real_canvas(picture: np.ndarray, real: dict) -> np.ndarray:
    """A real photo or page set on a 16:9 canvas, the way longedit.real_still_filter does it: a wide photo fills it
    (more is cropped below than above), anything else is shown whole on a dark, blurred copy of itself, and a tall page
    from its top and larger than the screen, so its heading can be read."""
    import longedit
    high, wide = picture.shape[:2]
    aspect, page = wide / high, longedit.real_page(real)
    big_w = int(min(3840, max(2304, wide)))
    big_h = round(big_w * HEIGHT / WIDTH)
    if not page and aspect >= (longedit.REAL_PERSON_ASPECT if longedit.real_person(real) else longedit.REAL_COVER_ASPECT):
        scale = max(big_w / wide, big_h / high)
        size = (math.ceil(wide * scale), math.ceil(high * scale))
        fitted = cv2.resize(picture, size, interpolation=cv2.INTER_LANCZOS4 if scale > 1 else cv2.INTER_AREA)
        left, top = (size[0] - big_w) // 2, round((size[1] - big_h) * 0.4)
        return fitted[top:top + big_h, left:left + big_w].copy()
    small = cv2.resize(picture, (480, 270), interpolation=cv2.INTER_AREA)
    behind = cv2.resize(cv2.GaussianBlur(small, (0, 0), 12), (big_w, big_h), interpolation=cv2.INTER_CUBIC)
    grey = cv2.cvtColor(cv2.cvtColor(behind, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    canvas = np.clip(cv2.addWeighted(behind, 0.7, grey, 0.3, -56), 0, 255).astype(np.uint8)
    tall = big_h * (longedit.PAGE_ZOOM if page and aspect < 1 else longedit.PAGE_SHARE if page else 1.0)
    across = big_w * (longedit.PAGE_SHARE if page else 1.0)
    tall = min(tall, across / aspect)
    size = (max(2, round(tall * aspect)), max(2, round(tall)))
    fitted = cv2.resize(picture, size, interpolation=cv2.INTER_LANCZOS4 if size[0] > wide else cv2.INTER_AREA)
    left = (big_w - size[0]) // 2
    top = round(big_h * 0.03) if size[1] > big_h else (big_h - size[1]) // 2
    shown = fitted[:big_h - top]
    canvas[top:top + shown.shape[0], left:left + size[0]] = shown
    return canvas


def _closer_real(canvas: np.ndarray, picture: np.ndarray, real: dict, move: dict) -> tuple[np.ndarray, dict]:
    """A closer framing of a real photo that stands on a blurred copy of itself: the camera goes into the photo, so that
    no strip of the blur is left at one side. A photo too narrow for that is framed around its middle."""
    import longedit
    high, wide = canvas.shape[:2]
    aspect = picture.shape[1] / picture.shape[0]
    if longedit.real_page(real) or aspect >= (longedit.REAL_PERSON_ASPECT if longedit.real_person(real) else longedit.REAL_COVER_ASPECT):
        return canvas, move
    across = min(wide, round(high * aspect))
    x, y = move['anchor']
    second = dict(move['second']) if move.get('second') else None
    if across < 0.7 * wide:
        if second:
            second['anchor'] = [0.5, second['anchor'][1]]
        return canvas, {**move, 'anchor': [0.5, y], 'second': second}
    left = (wide - across) // 2
    inside = lambda at: min(0.8, max(0.2, (at * wide - left) / across))
    if second:
        second['anchor'] = [inside(second['anchor'][0]), second['anchor'][1]]
    return canvas[:, left:left + across], {**move, 'framing': max(1.0, move['framing'] * across / wide),
                                           'anchor': [inside(x), y], 'second': second}


class Camera:
    """A still filmed by a camera with a reason to move. The same frame(at) and close() as presenter.Still.

    levels sets a painted picture's black and white points (presenter.stretch_levels); real, an archive record, keeps
    the picture's own tones and sets it whole on its canvas. Every step is sub-pixel, so nothing judders."""

    def __init__(self, path, move: dict, seconds: float, *, levels: bool = False, real: dict | None = None):
        picture = read_picture(path)
        if real:
            canvas = real_canvas(picture, real)
            picture, move = _closer_real(canvas, picture, real, move) if float(move.get('framing', 1.0)) > 1.0 else (canvas, move)
        elif levels:
            import presenter
            picture = presenter.stretch_levels(picture)
        height, width = picture.shape[:2]
        self.path = camera_path(move, seconds, width, height, room=1.0 if real else ROOM)
        # Only the part the camera sees, enlarged once so that the tightest window still has a pixel for every one on
        # the screen, plus a tenth: a push then never magnifies the enlargement.
        right, below = self.path[:, 0] + self.path[:, 2], self.path[:, 1] + self.path[:, 2] * HEIGHT / WIDTH
        left, top = max(0, int(self.path[:, 0].min()) - 4), max(0, int(self.path[:, 1].min()) - 4)
        part = picture[top:min(height, math.ceil(below.max()) + 4), left:min(width, math.ceil(right.max()) + 4)]
        scale = min(1.1 * WIDTH / float(self.path[:, 2].min()), 4000 / part.shape[1])
        size = (max(2, round(part.shape[1] * scale)), max(2, round(part.shape[0] * scale)))
        self.scale = (size[0] / part.shape[1], size[1] / part.shape[0])
        part = cv2.resize(part, size, interpolation=cv2.INTER_LANCZOS4 if scale > 1 else cv2.INTER_AREA)
        if scale > 1:  # An enlargement is soft: the same light sharpening as the studio's stills.
            part = cv2.addWeighted(part, 1.3, cv2.GaussianBlur(part, (0, 0), 1.4), -0.3, 0)
        self.picture, self.origin = part, (left, top)

    def frame(self, at: float) -> np.ndarray:
        place = min(max(0.0, at * FPS), len(self.path) - 1)
        low = int(place)
        high = min(low + 1, len(self.path) - 1)
        left, top, wide = self.path[low] + (self.path[high] - self.path[low]) * (place - low)
        across, down = WIDTH / (wide * self.scale[0]), WIDTH / (wide * self.scale[1])
        x, y = (left - self.origin[0]) * self.scale[0], (top - self.origin[1]) * self.scale[1]
        # Pixel centres: the middle of the first screen pixel lies half a pixel into the window.
        matrix = np.float64([[across, 0, 0.5 * across - 0.5 - across * x], [0, down, 0.5 * down - 0.5 - down * y]])
        return cv2.warpAffine(self.picture, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def close(self) -> None:
        self.picture = None


class StockCamera:
    """A stock clip with a push of its own (a locked-off clip, MV9) or a tighter framing (a second part of its line)."""

    def __init__(self, path, skip: float, move: dict):
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            raise RuntimeError(f'Unreadable clip: {path}')
        self.rate = self.video.get(cv2.CAP_PROP_FPS) or 30.0
        if skip:
            self.video.set(cv2.CAP_PROP_POS_MSEC, skip * 1000)
        self.read, self.last, self.path, self.move = 0, None, None, move

    def frame(self, at: float) -> np.ndarray:
        wanted = int(at * self.rate + 1e-6) + 1
        while self.read < wanted:
            good, picture = self.video.read()
            if not good:
                break  # The clip is over: its last frame is held, still moving.
            self.read, self.last = self.read + 1, picture
        if self.last is None:
            return np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        height, width = self.last.shape[:2]
        if self.path is None:
            self.path = camera_path(self.move, self.move['seconds'], width, height, room=1.0)
        left, top, wide = self.path[min(len(self.path) - 1, max(0, round(at * FPS)))]
        scale, source = WIDTH / wide, self.last
        if scale < 0.75:  # A 4K clip: made smaller first, properly, so fine detail does not shimmer.
            factor = scale * 1.1
            source = cv2.resize(source, (round(width * factor), round(height * factor)), interpolation=cv2.INTER_AREA)
            left, top, scale = left * factor, top * factor, scale / factor
        return cv2.warpAffine(source, np.float64([[scale, 0, -scale * left], [0, scale, -scale * top]]), (WIDTH, HEIGHT),
                              flags=cv2.INTER_LINEAR if scale < 1.3 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def close(self) -> None:
        self.video.release()


def camera_for(shot: dict, *, levels: bool = False):
    """The camera render_studio films a shot with, or None: the shot has no planned move and is filmed as before."""
    move = shot.get('camera')
    if not isinstance(move, dict):
        return None
    if move.get('look') == 'story' and shot['kind'] != 'clip':  # A told story's photos (story_moves).
        from .scene_look import StoryCamera
        return StoryCamera(shot['file'], move, shot['end'] - shot['start'], real=shot.get('real'), levels=levels)
    if shot['kind'] == 'clip':
        return StockCamera(shot['file'], float(shot.get('skip') or 0.0), move)
    return Camera(shot['file'], move, shot['end'] - shot['start'], levels=levels and not shot.get('real'), real=shot.get('real'))


# ----- where to aim, what stands still -------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _detector():
    return cv2.FaceDetectorYN.create(str(FACE_MODEL), '', (320, 180), 0.7) if FACE_MODEL.is_file() else None


def find_face(picture: np.ndarray) -> tuple[float, float] | None:
    """The middle of the largest clear face, 0..1 across and down, or None. A face under a twentieth of the picture's
    height is a figure in a landscape and does not count."""
    try:
        detector = _detector()
        if detector is None:
            return None
        height, width = picture.shape[:2]
        size = (640, max(2, round(640 * height / width)))
        detector.setInputSize(size)
        _, faces = detector.detect(cv2.resize(picture, size, interpolation=cv2.INTER_AREA))
        faces = [face for face in (faces if faces is not None else []) if face[3] >= size[1] / 20]
        if not faces:
            return None
        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])[:4]
        return float((x + w / 2) / size[0]), float((y + h / 2) / size[1])
    except cv2.error:
        log.warning('The face check failed', exc_info=True)
        return None


def interest(picture: np.ndarray) -> tuple[float, float]:
    """The thirds point with the most to look at (contrast against its surroundings), 0..1 across and down. Not the
    named thing, only where something is: a push then never ends on empty snow or sky."""
    grey = cv2.cvtColor(cv2.resize(picture, (192, 108), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 14)) + 0.7 * np.abs(cv2.Laplacian(cv2.GaussianBlur(grey, (0, 0), 1.2), cv2.CV_32F))
    around = cv2.GaussianBlur(detail, (0, 0), 14)
    spots = [(x, y) for y in (0.38, 0.5, 0.62) for x in (0.34, 0.5, 0.66)]
    return max(spots, key=lambda spot: float(around[int(spot[1] * 107), int(spot[0] * 191)]))


# What a photo is of, and a closer look must not lose: the smoke over Vienna had more contrast than the small bomber above it, so
# "the last flight" ended on smoke. A desert or a sky has no such thing: there the spot with the most to look at stays.
SUBJECTS = ('an airplane', 'a ship or a boat', 'a car or a truck', 'a train', 'a person', 'a group of people', 'a building', 'an animal', 'a machine',
            'a parachute', 'a mountain', 'an empty landscape', 'clouds in the sky', 'a letter or a document')
SUBJECTS_KEPT = 10  # The first ten (a man on his parachute was left for the houses far below him); the others are only there so that a landscape is called one.
SUBJECT_SURE, SUBJECT_LOST = -6.5, 3.5  # Clip-checker scores: the whole photo shows the thing; the closer look shows it this much less.


def subject_spot(picture: np.ndarray, closer: float, spot: tuple[float, float], look=None) -> tuple[float, float]:
    """spot, or where the photo's subject is when a window `closer` times smaller around spot would leave it out. look is the
    clip checker (fit.Matcher) when it is loaded; without it spot stays."""
    if look is None or closer <= 1.05:
        return spot
    high, wide = picture.shape[:2]

    def windows(smaller: float, places) -> list[np.ndarray]:
        half_x = min(wide, high * WIDTH / HEIGHT) / smaller / 2
        half_y = half_x * HEIGHT / WIDTH
        middles = [(min(wide - half_x, max(half_x, x * wide)), min(high - half_y, max(half_y, y * high))) for x, y in places]
        return [picture[int(y - half_y):int(y + half_y), int(x - half_x):int(x + half_x)] for x, y in middles]
    names = [f'a photo of {name}' for name in SUBJECTS]
    grid = [(x, y) for y in (0.17, 0.34, 0.5, 0.66, 0.83) for x in (0.17, 0.34, 0.5, 0.66, 0.83)]
    try:
        whole, shown = np.asarray(look.logits([picture, *windows(closer, [spot])], names))
        subject = int(whole.argmax())
        if subject >= SUBJECTS_KEPT or whole[subject] < SUBJECT_SURE:
            return spot
        seen = np.asarray(look.logits(windows(closer * 1.6, grid), names))[:, subject]  # Small windows say where it is.
    except (RuntimeError, ValueError):  # The graphics card is full: the spot found without it will do.
        log.warning('The subject of a photo could not be looked for', exc_info=True)
        return spot
    if seen.max() - shown[subject] < SUBJECT_LOST:
        return spot
    near = [place for place, score in zip(grid, seen) if score >= seen.max() - 1.0]
    return tuple(round(float(value), 4) for value in np.mean(near, axis=0))


def locked_off(path, skip: float = 0.0, seconds: float = 4.0, *, most: float = 0.9) -> bool:
    """Whether a clip's camera stands still and little happens in it: the mean difference between frames half a second
    apart is under `most` grey levels (long.motion.stock_clip.locked_off_mean_frame_difference_max)."""
    video = cv2.VideoCapture(str(path))
    try:
        rate = video.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(rate / 2))
        video.set(cv2.CAP_PROP_POS_MSEC, skip * 1000)
        before, moved = None, []
        for number in range(int(min(seconds, 4.0) * rate)):
            if not video.grab():
                break
            if number % step:
                continue
            good, frame = video.retrieve()
            if not good:
                break
            small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (0, 0), 1)
            if before is not None:
                moved.append(float(cv2.absdiff(small, before).mean()))
            before = small
        return bool(moved) and float(np.mean(moved)) < most
    finally:
        video.release()


def plan_moves(shots: list[dict], lines: list, style: dict | None, *, seed=0, number: int = 1,
               state: dict | None = None) -> list[dict]:
    """The shots with a 'camera' (still_move) on every still and on stock that stands still or is framed again. The
    input is unchanged, and with style=None the very same list comes back. lines are the chapter's sentences (text or
    {'text'}). state (cutplan.new_state) carries the last move from chapter to chapter: never the same twice running."""
    if style is None:
        return shots
    rng = random.Random(f'moves:{seed}:{number}')
    state = {} if state is None else state
    last = state.get('move')
    rule = get(style, 'long.motion.stock_clip', {})
    out = []
    seen: dict[str, tuple] = {}
    for place, shot in enumerate(shots):
        shot, after = dict(shot), shots[place + 1] if place + 1 < len(shots) else {}
        keep = 'push_in' if after.get('reason') == 'reveal' and after.get('kind') == 'picture' else None
        if shot['kind'] == 'presenter':
            out.append(shot)
            continue
        if shot.get('card'):  # A drawn card or the end bed moves by itself (cards.py): a second move would shake its text.
            out.append(shot)
            last = None
            continue
        index = int(shot.get('line') or 0)
        line = lines[index] if index < len(lines) else ''
        text = line.get('text', '') if isinstance(line, dict) else str(line)
        seconds, framing = shot['end'] - shot['start'], float(shot.get('framing') or 1.0)
        real, reason = shot.get('real'), shot.get('reason')
        try:
            if shot['kind'] == 'clip':
                skip, length = float(shot.get('skip') or 0), (shot.get('stock') or {}).get('duration')
                # A clip that ends inside its shot stands on its last frame: the push keeps that alive.
                still = bool(length) and skip + seconds > float(length) + 0.05 or locked_off(
                    shot['file'], skip, seconds, most=float(rule.get('locked_off_mean_frame_difference_max', 0.9)))
                if still or framing > 1.0:
                    kind = 'push_in' if 'push_in' not in (last, keep) else 'pull_out'
                    speed = rng.uniform(*rule.get('add_push_if_locked_off_pct_per_s', [1.0, 1.5])) if still else 0.0
                    shot['camera'] = {'kind': kind, 'speed': round(min(speed, 15 / seconds), 3), 'seconds': round(seconds, 3),
                                      'framing': framing, 'anchor': [0.5, 0.45], 'second': None, 'ease': 'none', 'why': 'locked off'}
                    last = kind if still else last
                    if not still:
                        last = None
                else:
                    last = None  # The clip's own movement stands between two stills.
                out.append(shot)
                continue
            file = str(shot['file'])
            if file not in seen:
                picture = read_picture(file)
                if real:  # Looked at as it is filmed: a face in an archive photo counts, whoever it was filed as.
                    picture = real_canvas(picture, real)
                seen[file] = (find_face(picture), interest(picture))
            face, spot = seen[file]
            if face and math.dist(face, spot) < 0.3:
                spot = None  # The most interesting place is the face: aim away from it.
            person = bool(real and (real.get('is_person') or real.get('victim') or real.get('kind') == 'portrait'))
            page = bool(real and real.get('kind') in ('document', 'newspaper', 'map'))
            shot['camera'] = still_move(text, last, seconds, style, rng, person=person, page=page,
                                        dread=reason == 'dread' or shot.get('section') == 'dread', reveal=reason == 'reveal',
                                        anchor=spot, face=None if page else face, framing=framing, keep=keep)
            last = shot['camera']['kind']
        except (RuntimeError, OSError, cv2.error):
            log.warning('No move could be planned for %s', shot.get('file'), exc_info=True)
        out.append(shot)
    state['move'] = last
    return out


# ----- a told story ------------------------------------------------------------------------------------------------------

TALL = 1.30  # A photo narrower than this is filmed from its foot to its head, or back: it fills the screen, no blurred bars.
PORTRAIT = 1.15     # An upright photo of a person is a print too: filling the screen with it cut off the co-pilot's cap.
SMALL_PERSON = 640  # A photo of people narrower than this would be blown up more than three times to fill the screen: it is shown as a print.
STORY_PACE = {'big': 0.7, 'moving': 1.35, '': 1.0}  # How fast the camera goes, next to an ordinary scene. (0.55 looked like a frozen
# picture: at the edge of the screen it moved under 4 pixels a second.)


def _tall_way(wide: float, high: float, face, spot, seconds: float, pace: float, last: str | None) -> tuple[str, float, float]:
    """(kind, from, to): the middles (0..1 down) of the first and the last window on a tall photo as wide as the screen."""
    half = wide * HEIGHT / WIDTH / high / 2  # Half a window, as a share of the photo's height.
    low, high_ = half, 1 - half  # Where a window's middle may be.
    way = min(high_ - low, 2 * half * 0.05 * pace * seconds)  # 5% of the screen's height a second.
    goal = min(high_, max(low, (face or spot)[1] + (half * 0.25 if face else 0.0)))
    if face:  # The face is in the picture from the first frame to the last.
        way = min(way, max(0.0, 2 * half * 0.35))
    up = goal <= 0.5 if last not in ('tilt_up', 'tilt_down') or face else last == 'tilt_down'
    if up:  # It ends on the thing worth seeing, or begins on it.
        end = goal if goal + way <= high_ else high_ - way
        return 'tilt_up', end + way, end
    start = goal if goal + way <= high_ else max(low, high_ - way)
    return 'tilt_down', start, start + way


def story_move(size: tuple[int, int], seconds: float, *, line: str = '', scene: str = '', mode: str = '', last: str | None = None,
               face=None, face_high: float = 0.0, spot=(0.5, 0.5), person: bool = False, page: bool = False, locks=(), style=None,
               rng: random.Random, seed: int = 0, top: float = 0.2) -> dict:
    """The camera of one photo in a told story (scene_look.StoryCamera). mode: 'big' (long and almost still), 'moving' (our person
    is on the way) or ''. locks: [[from, to]] in the shot's own seconds, the held silences: nothing moves in them.

    'from' and 'to' are windows on the photo ([middle x, middle y, size]); 'depth' is the same shot when the photo has a clean
    skyline: the camera then goes over the ground, and near and far move apart. A person's photo and a page have no depth and no
    weather, and nobody's face is zoomed into. top is where the photo's first detail lies (0..1 down): a tower keeps its head."""
    from . import scene_look
    wide, high = size
    aspect, seconds = wide / high, max(0.5, float(seconds))
    pace = STORY_PACE.get(mode, 1.0)
    asked = [kind for kind in motive(line, style) if kind != last] if style else []
    move = {'look': 'story', 'seconds': round(seconds, 3), 'framing': 1.0, 'locks': [[round(a, 3), round(b, 3)] for a, b in locks],
            'settle': seconds >= 6.0, 'why': mode or 'story', 'ease': 'out' if seconds >= 6.0 else 'none', 'second': None}
    x, y = spot
    if person:
        full_high = wide * HEIGHT / WIDTH / high  # One full-width window's share of the photo's height.
        if aspect < WIDTH / HEIGHT and face and face_high > 0.55 * full_high or aspect < TALL and not face or wide < SMALL_PERSON \
                or aspect < PORTRAIT:
            # It would lose his head, or nobody knows where the head is: the whole photo, as a print. Man after man: nearer, then away.
            kind, ends = 'pull_out' if last == 'push_in' else 'push_in', ([0.5, 0.5, 1.0], [0.5, 0.5, round(1 - min(0.08, 0.006 * pace * seconds), 4)])
            return {**move, 'kind': kind, 'speed': round(0.35 * pace, 3), 'anchor': [0.5, 0.5], 'stage': 'print',
                    'from': ends[kind == 'pull_out'], 'to': ends[kind != 'pull_out']}
        if aspect < TALL:
            kind, start, end = _tall_way(wide, high, face, spot, seconds, 0.5 * pace, last)
            return {**move, 'kind': kind, 'speed': round(2.5 * pace, 3), 'anchor': [0.5, round(end, 3)], 'from': [0.5, round(start, 4), 1.0],
                    'to': [0.5, round(end, 4), 1.0]}
        middle = min(0.56, max(0.40, (face or (0.5, 0.45))[1] + 0.10))
        way = min(0.045, 0.0045 * pace * seconds)
        left = last == 'pan_right' or last != 'pan_left' and rng.random() < 0.5
        across = (0.5 + way / 2, 0.5 - way / 2) if left else (0.5 - way / 2, 0.5 + way / 2)
        return {**move, 'kind': 'pan_left' if left else 'pan_right', 'speed': round(0.45 * pace, 3), 'anchor': [0.5, round(middle, 3)],
                'from': [round(across[0], 4), round(middle, 4), 0.94], 'to': [round(across[1], 4), round(middle, 4), 0.94]}
    if page:
        if aspect < TALL:  # From its heading slowly down, at reading pace.
            half = wide * HEIGHT / WIDTH / high / 2
            way = min(1 - 2 * half, 2 * half * 0.022 * seconds)
            return {**move, 'kind': 'tilt_down', 'speed': 2.2, 'anchor': [0.5, 0.1], 'from': [0.5, round(half, 4), 0.98],
                    'to': [0.5, round(half + way, 4), 0.98]}
        way = min(0.16, 0.012 * seconds)
        return {**move, 'kind': 'push_in', 'speed': 1.2, 'anchor': [round(x, 3), round(y, 3)], 'from': [0.5, 0.45, 0.97],
                'to': [round(0.5 + (x - 0.5) * 0.35, 4), round(0.45 + (y - 0.45) * 0.35, 4), round(0.97 - way, 4)]}
    weather = scene_look.weather_of(line, scene)
    move['life'] = {'seed': int(seed), 'lamp': True, **({'weather': weather} if weather else {})}
    move['drift'] = round((-1 if seed % 2 else 1) * 0.0017, 5)  # The clouds: a sixth of a percent of the photo a second.
    if aspect < TALL:
        kind, start, end = _tall_way(wide, high, face, spot, seconds, pace, last)
        return {**move, 'kind': kind, 'speed': round(5 * pace, 3), 'anchor': [0.5, round(end, 3)], 'from': [0.5, round(start, 4), 1.0],
                'to': [0.5, round(end, 4), 1.0]}
    kinds = [kind for kind in ('push_in', 'pull_out', 'pan_left', 'pan_right') if kind != last and not (kind == 'push_in' and face)]
    share = {'push_in': 0.46, 'pull_out': 0.20, 'pan_left': 0.17, 'pan_right': 0.17}
    kind = next((('pan_left' if 'pan_left' in kinds else 'pan_right') if wish == 'pan' else wish for wish in asked
                 if wish in kinds or wish == 'pan'), None) or rng.choices(kinds, [share[one] for one in kinds])[0]
    # The plain way of it: a slow, straight move on the flat photo.
    zoom, slide = min(0.15, 0.011 * pace * seconds), min(0.09, 0.0085 * pace * seconds)
    half = min(wide, high * WIDTH / HEIGHT) * HEIGHT / WIDTH / high / 2  # Half the widest window, in shares of the photo's height.
    level = min(0.47, max(half, top + half - 0.03))  # The windows' middle: higher when something reaches up there.
    aim = (0.5 + (x - 0.5) * 0.6, level + (y - 0.5) * 0.6 if level > 0.45 else level + (y - 0.5) * 0.15)
    if kind in ('push_in', 'pull_out'):
        outer, inner = [0.5, round(level, 4), 0.98], [round(aim[0], 4), round(aim[1], 4), round(0.98 - zoom, 4)]
        way = (outer, inner) if kind == 'push_in' else (inner, outer)
    else:
        side = -1 if kind == 'pan_left' else 1
        size_ = round(0.98 - slide, 4)
        way = tuple([round(0.5 + turn * side * slide / 2, 4), round(aim[1], 4), size_] for turn in (-1, 1))
    # The deep way of it: the camera goes over the ground toward the subject, away from it, or along the shore.
    ahead, beside = min(0.22, 0.022 * pace * seconds), min(0.050, 0.0062 * pace * seconds)
    closer = min(0.05, 0.004 * pace * seconds)
    if kind in ('push_in', 'pull_out'):
        near, far = [round(0.5 + (x - 0.5) * 0.12, 4), round(level, 4), round(0.95 - closer, 4)], [0.5, round(level, 4), 0.95]
        turn = beside * 0.35 * (1 if seed % 3 else -1)
        deep = {'forward': [0.0, ahead], 'side': [-turn / 2, turn / 2], 'from': far, 'to': near} if kind == 'push_in' else \
            {'forward': [ahead, 0.0], 'side': [turn / 2, -turn / 2], 'from': near, 'to': far}
    else:
        side = -1 if kind == 'pan_left' else 1
        deep = {'forward': [0.0, ahead * 0.3], 'side': [-side * beside / 2, side * beside / 2], 'from': [0.5, round(level, 4), 0.94], 'to': [0.5, round(level, 4), 0.94]}
    deep = {name: [round(value, 5) for value in row] for name, row in deep.items()}
    return {**move, 'kind': kind, 'speed': round(1.1 * pace, 3), 'anchor': [round(x, 3), round(y, 3)], 'aim': [round(x, 3), round(y, 3)],
            'from': way[0], 'to': way[1], 'depth': deep}


def closer_move(move: dict, size: tuple[int, int], closer: float, spot=(0.5, 0.5), last: str | None = None) -> dict:
    """story_move's camera on a closer look at the same photo (cutplan.closer_looks): windows that much smaller around what is
    worth seeing, never past the photo's edge, and a move of its own kind, flat (a detail has no near and far)."""
    wide, high = size
    across = min(wide, high * WIDTH / HEIGHT)
    kind = 'pull_out' if (last or move['kind']) == 'push_in' else 'push_in'
    seconds = float(move['seconds'])
    small, large = 1 / closer * (1 - min(0.10, 0.011 * seconds)), 1 / closer

    def at(part: float, size_: float) -> list[float]:
        half_x, half_y = across * size_ / wide / 2, across * size_ * HEIGHT / WIDTH / high / 2
        x, y = 0.5 + (spot[0] - 0.5) * part, 0.5 + (spot[1] - 0.5) * part
        return [round(min(1 - half_x, max(half_x, x)), 4), round(min(1 - half_y, max(half_y, y)), 4), round(size_, 4)]
    rows = [at(0.85, large), at(1.0, small)]
    move = {key: value for key, value in move.items() if key not in ('depth', 'aim', 'stage')}
    return {**move, 'kind': kind, 'from': rows[kind == 'pull_out'], 'to': rows[kind != 'pull_out'], 'closer': closer}


def story_moves(shots: list[dict], lines: list, marks: list[dict], style: dict | None, *, seed=0, number: int = 1,
                state: dict | None = None, pauses=(), look=None) -> list[dict]:
    """plan_moves for a told story: every photo gets a story_move. look: the clip checker, when it is loaded (subject_spot). marks: what each line is (cutplan.story_marks); pauses: the
    chapter's held silences ([from, to] in chapter seconds). A clip keeps the camera it was filmed with. The input is unchanged."""
    from . import scene_look
    rng = random.Random(f'story-moves:{seed}:{number}')
    state = {} if state is None else state
    last, out = state.get('move'), []
    for place, shot in enumerate(shots):
        shot = dict(shot)
        if shot['kind'] == 'presenter' or shot.get('card'):
            out.append(shot)
            last = None if shot.get('card') else last
            continue
        index = int(shot.get('line') or 0)
        line = lines[index] if index < len(lines) else ''
        text = line.get('text', '') if isinstance(line, dict) else str(line)
        mark = marks[index] if index < len(marks) else {}
        real, seconds = shot.get('real'), shot['end'] - shot['start']
        if shot['kind'] == 'clip':
            length = (shot.get('stock') or {}).get('duration')
            if length and float(shot.get('skip') or 0) + seconds > float(length) + 0.05:  # It would freeze: it is kept alive.
                shot['camera'] = {'kind': 'push_in', 'speed': round(min(1.2, 12 / seconds), 3), 'seconds': round(seconds, 3), 'framing': 1.0,
                                  'anchor': [0.5, 0.45], 'second': None, 'ease': 'none', 'why': 'the clip is shorter than its line'}
            if scene_look.is_night(text, str(mark.get('when') or '')):   # Midday clouds stood behind "that night, back at the base".
                shot['night'] = True
            last = None
            out.append(shot)
            continue
        try:
            picture = read_picture(shot['file'])
            high, wide = picture.shape[:2]
            face, face_high = _face_of(picture)
            person = bool(real and (real.get('is_person') or real.get('victim') or real.get('kind') == 'portrait'))
            page = bool(real and real.get('kind') in ('document', 'newspaper', 'map'))
            locks = [[max(0.0, a - shot['start']), min(seconds, b - shot['start'])] for a, b in pauses
                     if b > shot['start'] + 0.2 and a < shot['end'] - 0.2]
            dark = real and not (person or page) and scene_look.is_night(text, str(mark.get('when') or ''))
            shot['camera'] = story_move((wide, high), seconds, line=text, scene=f"{mark.get('where') or ''} {mark.get('when') or ''}".strip(),
                                        mode='big' if mark.get('big') else 'moving' if mark.get('moving') else '', last=last,
                                        face=None if page else face, face_high=face_high, spot=interest(picture), person=person, page=page,
                                        locks=locks, style=style, rng=rng, seed=rng.randrange(100000), top=first_detail(picture))
            if dark:
                shot['camera']['night'] = True
            if shot.get('closer'):
                shot['camera'] = closer_move(shot['camera'], (wide, high), float(shot['closer']),
                                             subject_spot(picture, float(shot['closer']), interest(picture), look), last)
            if shot.get('ending'):
                shot['camera']['ending'] = dict(shot['ending'])
            last = shot['camera']['kind']
        except (RuntimeError, OSError, cv2.error):
            log.warning('No story move could be planned for %s', shot.get('file'), exc_info=True)
        out.append(shot)
    state['move'] = last
    return grounded(out)


def grounded(shots: list[dict]) -> list[dict]:
    """Every print of a person lies over the scene that was shown just before it, out of focus (scene_look.ground_of): he is in the
    story, not on an empty table. Faces one after another share one scene. Before the first scene: the one that comes next. A
    page, a card and another face are no scene."""
    def scene(shot: dict) -> dict | None:
        real, camera = shot.get('real'), shot.get('camera') or {}
        if shot['kind'] == 'presenter' or shot.get('card') or not shot.get('file') or camera.get('stage') == 'print':
            return None
        if real and (real.get('is_person') or real.get('victim') or real.get('kind') in ('portrait', 'document', 'newspaper', 'map')):
            return None
        spec = {'file': str(shot['file'])}
        if shot['kind'] == 'clip':
            spec['at'] = round(float(shot.get('skip') or 0) + 0.6 * (shot['end'] - shot['start']), 3)
        if shot.get('night') or camera.get('night'):
            spec['night'] = True
        return spec
    scenes = [scene(shot) for shot in shots]
    behind = None
    for place, shot in enumerate(shots):
        behind = scenes[place] or behind
        if (shot.get('camera') or {}).get('stage') == 'print':
            spec = behind or next((row for row in scenes[place:] if row), None)
            if spec:
                shot['camera'] = {**shot['camera'], 'ground': spec}
    return shots


def first_detail(picture: np.ndarray) -> float:
    """How far down (0..1) the first clear thing in a picture begins: the head of a tower, not a cloud."""
    grey = cv2.cvtColor(cv2.resize(picture, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    sharp = np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 3)) > 22
    rows = np.flatnonzero(sharp.sum(axis=1) >= 3)
    return float(rows[0]) / 270 if rows.size else 0.2


def _face_of(picture: np.ndarray) -> tuple[tuple[float, float] | None, float]:
    """The clearest face's middle (0..1) and its height as a share of the photo's, or (None, 0)."""
    try:
        detector = _detector()
        if detector is None:
            return None, 0.0
        high, wide = picture.shape[:2]
        size = (640, max(2, round(640 * high / wide)))
        detector.setInputSize(size)
        _, faces = detector.detect(cv2.resize(picture, size, interpolation=cv2.INTER_AREA))
        faces = [face for face in (faces if faces is not None else []) if face[3] >= size[1] / 20]
        if not faces:
            return None, 0.0
        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])[:4]
        return (float((x + w / 2) / size[0]), float((y + h / 2) / size[1])), float(h / size[1])
    except cv2.error:
        log.warning('The face check failed', exc_info=True)
        return None, 0.0
