"""Full-screen cards for long videos and the bed the video ends on (EDIT_HOOKS.md H9 and H11).

number_card, quote_card, timeline_card, document_card, map_card and end_bed each write one short silent MP4, so the
presenter look plays it as a clip (kind 'clip', 'card': its type). What each needs to be true is checked here:

- a quote is printed only when its words are in the sources, and its source is printed with it (QuoteError otherwise);
- a page is a real scan, and a line is only highlighted when the caller says where on the page it is (locate_quote
  finds English print with the text reader built into Windows; nothing is installed);
- a map is drawn only from Natural Earth files in assets/map/ (cards_map.MAP_FILES) and is None without them.

Every function takes the edit style (youtuber/editstyle.py). With style=None nothing is drawn and None (or the input)
comes back, so the video is made exactly as today. The same input gives the same file.

Two faces: Palatino for words someone said, Bahnschrift for data (numbers, dates, places). The text stands still so it
can be read; the picture or plate behind it is what moves. The cards carry their own dark, cool look: the chapter must
only add its grain to them (longedit.shot_look -> 'plain').
"""
from __future__ import annotations

import functools
import logging
import math
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from footage import FPS
from local_runtime import ROOT, executable

from .editstyle import get

log = logging.getLogger(__name__)

WIDTH, HEIGHT = 1920, 1080
SAFE_X, SAFE_Y = 150, 72  # Nothing is set closer to an edge than this (5% is 96 and 54).
CAPTION_TOP = 905  # Burned-in subtitles live under this line: a card that keeps them leaves it clear.
TAG_BOTTOM = 96  # The chapter tag sits in the top right corner above this.
SPARE = 1.25  # Each file is this much longer than asked: insert_cards may keep a card up to 1.2 s longer, and it must not freeze.
FONTS = Path('C:/Windows/Fonts')
FACES = {  # The first file found is used. Bahnschrift is a variable font: (weight, width) picks the cut.
    'words': ('pala.ttf', 'georgia.ttf', 'times.ttf', 'DejaVuSerif.ttf'),
    'words_italic': ('palai.ttf', 'georgiai.ttf', 'timesi.ttf', 'DejaVuSerif-Italic.ttf'),
    'data': ('bahnschrift.ttf', 'segoeui.ttf', 'arial.ttf', 'DejaVuSans.ttf'),
}
# Per grade look of edit_style.json. Colours are red, green, blue.
LOOKS = {
    'fear_cool_desaturated': {'plate': (35, 42, 51), 'glow': (66, 77, 90), 'ink': (236, 236, 231),
                              'soft': (164, 173, 182), 'accent': (214, 62, 66), 'saturation': 0.5},
    'warm_archive': {'plate': (48, 41, 33), 'glow': (88, 75, 58), 'ink': (243, 236, 221),
                     'soft': (190, 176, 154), 'accent': (208, 132, 60), 'saturation': 0.6},
    'neutral': {'plate': (38, 41, 46), 'glow': (72, 78, 86), 'ink': (241, 242, 243),
                'soft': (174, 180, 187), 'accent': (232, 178, 60), 'saturation': 0.75},
}
MARKER = (255, 230, 142)  # The highlighter on a page: multiplied, so the print under it stays black.
MONTHS = ('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November',
          'December')


class CardError(ValueError):
    """The card cannot be made as asked. The caller leaves it out and keeps its picture."""


class QuoteError(CardError):
    """The quote is not in the sources, has no source to print, or is too short or long for a card."""


# ---------------------------------------------------------------- small maths

def ease_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def ease_in_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def read_seconds(text: str, style: dict | None) -> float:
    """How long text must stand still to be read twice (TX2)."""
    words = len(str(text).split())
    rule = get(style, 'long.text.hold_s', {}) or {}
    return min(float(rule.get('cap', 7.0)),
               max(float(rule.get('floor', 1.5)), float(rule.get('per_word', 0.6)) * words) + float(rule.get('plus', 0.5)))


def look_of(style: dict | None) -> dict:
    name = str(get(style, 'long.grade.look', '') or '')
    return LOOKS.get(name) or LOOKS['neutral']


def _luminance(rgb) -> np.ndarray:
    """WCAG relative luminance of 0-255 RGB values (last axis)."""
    value = np.asarray(rgb, np.float32) / 255
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def contrast(ink, behind: np.ndarray) -> float:
    """The contrast ratio of a text colour against a BGR patch, taken at the patch's worst (97th percentile) spot."""
    patch = np.asarray(behind)[..., ::-1].reshape(-1, 3)
    light = float(_luminance(ink))
    levels = _luminance(patch[:: max(1, len(patch) // 40000)])
    worst = float(np.percentile(levels, 97 if light > np.median(levels) else 3))
    high, low = max(light, worst), min(light, worst)
    return (high + 0.05) / (low + 0.05)


# ---------------------------------------------------------------- text

@functools.lru_cache(maxsize=64)
def font(face: str, size: int, weight: int = 400, width: int = 100) -> ImageFont.FreeTypeFont:
    for name in FACES[face]:
        for folder in (FONTS, ROOT / 'assets' / 'fonts'):
            if (folder / name).exists():
                made = ImageFont.truetype(str(folder / name), size)
                if name == 'bahnschrift.ttf':
                    try:
                        made.set_variation_by_axes([weight, width])
                    except OSError:  # An old FreeType: the regular cut is used.
                        pass
                return made
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


@functools.lru_cache(maxsize=512)
def _has(face, letter: str) -> bool:
    """False when the font has no such letter (it would draw its empty box)."""
    def drawn(char: str) -> bytes:
        plate = Image.new('L', (80, 80), 0)
        ImageDraw.Draw(plate).text((10, 60), char, font=face.font_variant(size=40), fill=255, anchor='ls')
        return plate.tobytes()
    return letter.isspace() or drawn(letter) != drawn('\uffff')


def set_text(text: str, face) -> str:
    """The text as it is printed: a real apostrophe, and a dash where the font has no minus sign. CardError when a
    letter is not in the font: an empty box on the screen is worse than no card."""
    text = re.sub(r"(?<=\w)'(?=\w)", '’', str(text))
    for minus in '−':
        if minus in text and not _has(face, minus):
            text = text.replace(minus, '–')
    missing = [letter for letter in dict.fromkeys(text) if not _has(face, letter)]
    if missing:
        raise CardError(f'The font has no {"".join(missing)!r}')
    return text


def text_width(text: str, face, track: float = 0.0) -> float:
    return face.getlength(text) + track * max(0, len(text) - 1)


class Text:
    """One line of set text: its alpha, colour and place. (x, y) is the left end of the baseline."""

    PAD = 40

    def __init__(self, text: str, face, colour, x: float, y: float, *, track: float = 0.0, shade: float = 0.5):
        text = set_text(text, face)
        self.text, self.colour, self.x, self.y = text, colour, x, y
        self.width = text_width(text, face, track)
        up, down = face.getmetrics()
        self.up, pad = up, self.PAD
        plate = Image.new('L', (math.ceil(self.width) + 2 * pad, up + down + 2 * pad), 0)
        pen = ImageDraw.Draw(plate)
        if track:
            along = 0.0
            for letter in text:
                pen.text((pad + along, pad + up), letter, font=face, fill=255, anchor='ls')
                along += face.getlength(letter) + track
        else:
            pen.text((pad, pad + up), text, font=face, fill=255, anchor='ls')
        self.alpha = np.asarray(plate, np.float32) / 255
        self.ink = plate.getbbox() or (0, 0, 1, 1)
        # A soft, wide shade under the letters: they stay readable on a bright part of a picture, with no hard edge.
        self.shade = cv2.GaussianBlur(self.alpha, (0, 0), 12) * shade if shade else None
        self.kept = None  # (amount, what stays of the frame, what is added): text at rest is only laid on.

    def box(self) -> tuple[int, int, int, int]:
        """Where its ink is on the screen: left, top, right, bottom."""
        left, top = self.x - self.PAD, self.y - self.up - self.PAD
        return (int(left + self.ink[0]), int(top + self.ink[1]), int(left + self.ink[2]), int(top + self.ink[3]))

    def draw(self, frame: np.ndarray, amount: float, dx: float = 0.0, dy: float = 0.0) -> None:
        if amount <= 0.002:
            return
        x, y = self.x - self.PAD + dx, self.y - self.up - self.PAD + dy
        left, top = math.floor(x), math.floor(y)
        alpha, shade = self.alpha, self.shade
        if abs(x - round(x)) > 0.02 or abs(y - round(y)) > 0.02:  # On its way: placed between the pixels.
            shift = np.float32([[1, 0, x - left], [0, 1, y - top]])
            alpha = cv2.warpAffine(alpha, shift, alpha.shape[::-1])
        else:
            left, top = round(x), round(y)
            amount = round(min(1.0, amount), 3)
            if self.kept is None or self.kept[0] != amount:
                stays = (1 - alpha * amount) * (1 - (0 if shade is None else shade) * amount)
                ink = np.float32([self.colour[2], self.colour[1], self.colour[0]]) * (alpha * amount)[..., None]
                self.kept = (amount, cv2.merge([np.uint8(stays * 255 + 0.5)] * 3), np.uint8(ink + 0.5))
            high, wide = alpha.shape
            x0, y0, x1, y1 = max(0, left), max(0, top), min(frame.shape[1], left + wide), min(frame.shape[0], top + high)
            if x1 > x0 and y1 > y0:
                part = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
                under = frame[y0:y1, x0:x1]
                under[:] = cv2.add(cv2.multiply(under, self.kept[1][part], scale=1 / 255), self.kept[2][part])
            return
        if shade is not None:
            _blend(frame, shade, (0, 0, 0), left, top, amount)
        _blend(frame, alpha, self.colour, left, top, amount)


def _blend(frame: np.ndarray, alpha: np.ndarray, colour, left: int, top: int, amount: float = 1.0) -> None:
    high, wide = alpha.shape
    x0, y0, x1, y1 = max(0, left), max(0, top), min(frame.shape[1], left + wide), min(frame.shape[0], top + high)
    if x1 <= x0 or y1 <= y0:
        return
    part = alpha[y0 - top:y1 - top, x0 - left:x1 - left, None] * float(min(1.0, amount))
    under = frame[y0:y1, x0:x1].astype(np.float32)
    ink = np.float32([colour[2], colour[1], colour[0]])
    frame[y0:y1, x0:x1] = (under + (ink - under) * part + 0.5).astype(np.uint8)


def bar(frame: np.ndarray, x: float, y: float, wide: float, high: float, colour, amount: float = 1.0) -> None:
    """A filled bar with exact, soft ends (a rule that grows does not jump from pixel to pixel)."""
    if wide <= 0 or amount <= 0:
        return
    left, top = math.floor(x), math.floor(y)
    columns = np.arange(left, math.ceil(x + wide) + 1, dtype=np.float32)
    rows = np.arange(top, math.ceil(y + high) + 1, dtype=np.float32)
    across = np.clip(np.minimum(columns + 1, x + wide) - np.maximum(columns, x), 0, 1)
    down = np.clip(np.minimum(rows + 1, y + high) - np.maximum(rows, y), 0, 1)
    _blend(frame, np.outer(down, across), colour, left, top, amount)


@functools.lru_cache(maxsize=32)
def _disc(radius: float, ring: float) -> np.ndarray:
    size = math.ceil(radius) + 3
    y, x = np.mgrid[-size:size + 1, -size:size + 1].astype(np.float32)
    away = np.hypot(x, y)
    disc = np.clip(radius - away + 0.5, 0, 1)
    return disc - np.clip(radius - ring - away + 0.5, 0, 1) if ring else disc


def dot(frame: np.ndarray, x: float, y: float, radius: float, colour, amount: float = 1.0, ring: float = 0.0) -> None:
    disc = _disc(round(radius, 1), ring)
    left, top = math.floor(x), math.floor(y)
    moved = cv2.warpAffine(disc, np.float32([[1, 0, x - left], [0, 1, y - top]]), (disc.shape[1] + 1, disc.shape[0] + 1))
    _blend(frame, moved, colour, left - disc.shape[1] // 2, top - disc.shape[0] // 2, amount)


def wrap(words: list[str], face, limit: float, track: float = 0.0) -> list[list[int]] | None:
    """The word numbers of each line: the fewest lines that fit, broken so that they are about equally long and none
    ends on a small word. None when one word is wider than the limit."""
    space = face.getlength(' ')
    widths = [text_width(word, face, track) for word in words]
    if not words or max(widths) > limit:
        return None if words else []
    count = len(words)
    weak = {'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'and', 'but', 'or', 'his', 'her', 'their', 'not', 'was'}
    least = [(math.inf, math.inf, 0)] * count + [(0, 0.0, 0)]
    for start in range(count - 1, -1, -1):
        wide = -space
        for end in range(start + 1, count + 1):
            wide += widths[end - 1] + space
            if wide > limit:
                break
            lines, cost, _ = least[end]
            slack = (1 - wide / limit) ** 2 * (0.75 if end == count else 1.0)
            if end < count and words[end - 1].lower().strip('“”"\'') in weak:
                slack += 0.05
            least[start] = min(least[start], (lines + 1, cost + slack, end))
    rows, place = [], 0
    while place < count:
        end = least[place][2]
        rows.append(list(range(place, end)))
        place = end
    return rows


# ---------------------------------------------------------------- what is behind the text

@functools.lru_cache(maxsize=4)
def _cloud(seed: int, wide: int, high: int) -> np.ndarray:
    """Soft, uneven tone, -1 to 1: the plate reads as a surface in low light and not as a flat colour."""
    rng = np.random.default_rng(seed)
    total = np.zeros((high, wide), np.float32)
    for cells, amount in ((3, 1.0), (7, 0.5), (17, 0.22), (60, 0.09)):
        small = rng.standard_normal((max(2, cells * high // wide) + 2, cells + 2)).astype(np.float32)
        total += cv2.resize(small, (wide, high), interpolation=cv2.INTER_CUBIC) * amount
    return np.clip(total / (2.2 * float(total.std()) + 1e-6), -1, 1)


def read_picture(path) -> np.ndarray:
    """A picture file as BGR. OpenCV cannot open a path with some letters on Windows, so the bytes are read first."""
    try:
        picture = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    except OSError as exc:
        raise CardError(f'The picture could not be read: {Path(path).name}') from exc
    if picture is None:
        raise CardError(f'The picture could not be read: {Path(path).name}')
    return picture


def cover(picture: np.ndarray, wide: int, high: int, lift: float = 0.42) -> np.ndarray:
    """The picture filling wide x high; more is cropped from the bottom than from the top."""
    scale = max(wide / picture.shape[1], high / picture.shape[0])
    size = (max(wide, round(picture.shape[1] * scale)), max(high, round(picture.shape[0] * scale)))
    fitted = cv2.resize(picture, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    top, left = round((size[1] - high) * lift), (size[0] - wide) // 2
    return fitted[top:top + high, left:left + wide]


class Backdrop:
    """What moves behind the text: a real picture, dimmed and cooled, or a dark plate. It drifts from its first frame
    to its last (constant speed, no start and no stop), toward one side and very slightly closer."""

    OVER = 1.16

    def __init__(self, look: dict, seconds: float, *, picture=None, seed: int = 0, dim: float = 0.5, soft: float = 0.0,
                 side: str = 'left', travel: float | None = None, level: float | None = None):
        self.seconds = max(0.5, seconds)
        wide, high = round(WIDTH * self.OVER), round(HEIGHT * self.OVER)
        self.look, self.seed = look, seed
        plate = np.float32(look['plate'][::-1])
        glow = np.float32(look['glow'][::-1])
        y, x = np.mgrid[0:high, 0:wide].astype(np.float32)
        x, y = x / wide, y / high
        if picture is None:
            # One low light off to a side, and an uneven surface.
            at = (0.70, 0.34) if side == 'left' else (0.30, 0.34)
            pool = np.exp(-(((x - at[0]) / 0.42) ** 2 + ((y - at[1]) / 0.48) ** 2))
            tone = pool + 0.20 * _cloud(seed % 997, wide, high)
            made = plate + (glow - plate) * tone[..., None]
        else:
            photo = picture if isinstance(picture, np.ndarray) else read_picture(picture)
            made = cover(photo, wide, high).astype(np.float32)
            if soft:
                made = cv2.GaussianBlur(made, (0, 0), soft)
            grey = made @ np.float32([0.114, 0.587, 0.299])
            made = grey[..., None] + (made - grey[..., None]) * look['saturation']
            made *= (1 - dim)
            if level:  # A night picture and a snow field both end at the same brightness.
                made *= float(np.clip(level / max(1.0, float(made.mean())), 0.35, 2.6))
            made = made * 0.86 + plate * 0.14 + made * (glow / glow.mean() - 1) * 0.35  # The plate's cool tone.
            if side:
                near = 1 - x if side == 'left' else x
                made = made + (plate * 0.62 - made) * (np.clip((near - 0.30) / 0.55, 0, 1) ** 1.2 * 0.74)[..., None]
        falloff = 1 - 0.30 * np.clip(np.hypot((x - 0.5) * 1.05, (y - 0.5) * 0.95) - 0.28, 0, 1) / 0.45
        made *= falloff[..., None]
        made += np.random.default_rng(seed + 5).normal(0, 1.1, (high, wide, 1)).astype(np.float32)  # No banding.
        self.picture = np.clip(made, 0, 255).astype(np.uint8)
        rng = np.random.default_rng(seed + 11)
        self.way = 1 if rng.random() < 0.5 else -1
        self.tilt = float(rng.uniform(-0.35, 0.35))
        reach = (WIDTH * (self.OVER - 1)) * 0.5
        # About 0.6% of the frame a second sideways, and 0.6% closer: seen, never noticed.
        self.travel = min(reach * 0.9, (0.0055 if travel is None else travel) * WIDTH * self.seconds)

    def darken(self, share: float) -> None:
        self.picture = (self.picture.astype(np.float32) * share).astype(np.uint8)

    def frame(self, at: float) -> np.ndarray:
        along = at / (self.seconds + SPARE)
        zoom = 1.0 + 0.0055 * at if self.seconds < 12 else 1.0 + 0.04 * along
        high, wide = self.picture.shape[:2]
        x = wide / 2 + self.way * (along - 0.5) * self.travel
        y = high / 2 + self.tilt * (along - 0.5) * self.travel
        matrix = np.float32([[zoom, 0, WIDTH / 2 - zoom * x], [0, zoom, HEIGHT / 2 - zoom * y]])
        return cv2.warpAffine(self.picture, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)


def settle(backdrop: Backdrop, texts, style: dict | None, moments=(0.0, 0.5, 1.0)) -> float:
    """Darken the backdrop until every text has the contrast the style asks for (TX6). Returns the lowest one found."""
    need = float(get(style, 'long.text.contrast_min', 4.5) or 4.5) * 1.12  # A margin: the grain is added later.
    least = math.inf
    for _ in range(6):
        least = math.inf
        frames = [backdrop.frame(backdrop.seconds * part) for part in moments]
        for text in texts:
            left, top, right, bottom = text.box()
            for frame in frames:
                patch = frame[max(0, top):max(0, bottom) + 1, max(0, left):max(0, right) + 1]
                if patch.size:
                    least = min(least, contrast(text.colour, patch))
        if least >= need:
            break
        backdrop.darken(0.86)
    return round(least, 2) if math.isfinite(least) else 21.0


# ---------------------------------------------------------------- the file

def film(output, seconds: float, frame_at) -> Path:
    """Write frame_at(time) as a silent H.264 clip, SPARE longer than seconds. Same settings as a filmed real
    still (longedit.STILL_CLIP), two threads."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pix_fmt',
               'bgr24', '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-',
               '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '14', '-threads', '2', '-colorspace', 'bt709',
               '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-an', str(output)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    problem = ''
    try:
        for number in range(round((seconds + SPARE) * FPS)):
            process.stdin.write(np.ascontiguousarray(frame_at(number / FPS)).tobytes())
        process.stdin.close()
    except (BrokenPipeError, OSError) as exc:
        problem = str(exc)
    finally:
        if process.stdin and not process.stdin.closed:
            try:
                process.stdin.close()
            except OSError:
                pass
        problem += process.stderr.read().decode('utf-8', 'replace')[-1500:]
        process.stderr.close()
        if process.wait() != 0:
            raise RuntimeError(f'The card could not be encoded: {problem}')
    return output


def _made(kind: str, output: Path, seconds: float, **more) -> dict:
    return {'card': kind, 'file': str(output), 'seconds': round(float(seconds), 3), 'reason': more.pop('reason', kind),
            **more}


def _boxes(texts) -> list[tuple[int, int, int, int]]:
    return [text.box() for text in texts]


# ---------------------------------------------------------------- key number (TX7)

def number_card(text: str, unit: str, seconds: float, style: dict | None, output, *, note: str = '', before: str = '',
                picture=None, seed: int = 0) -> dict | None:
    """One number, large, with its unit: ('−30', '°C'), ('1.5', 'km'), ('9', 'hikers'). note: one short line under it
    in the voice's own words ('from the camp'). before: what the voice says in front of it when that changes the fact
    ('about', 'nearly'). picture: a real picture to stand behind it, else a plate.
    The number is on the screen from the first frame, so put the card's start on the spoken number."""
    if style is None:
        return None
    text, unit, note = str(text).strip(), str(unit or '').strip(), str(note or '').strip()
    if not re.fullmatch(r'[−–-]?\d[\d,.]*', text):
        raise CardError(f'Not a number: {text!r}')
    text = re.sub(r'^[–-]', '−', text)
    if len(note.split()) > int(get(style, 'long.text.max_words', 8)) + 2:
        raise CardError('The line under the number is too long')
    look, x = look_of(style), SAFE_X + 10
    size = 400
    while size > 160 and font('data', size, 340, 88).getlength(text) > WIDTH * 0.60:
        size -= 20
    face = font('data', size, 340, 88)
    text = set_text(text, face)
    base = 620 if note else 660
    letters, along = [], float(x)
    for index, letter in enumerate(text):
        letters.append(Text(letter, face, look['ink'], along, base, shade=0.35))
        along = x + face.getlength(text[:index + 1])
    symbol = unit.startswith('°') or unit in ('%', '$', '€', '£')
    unit_face = font('data', round(size * (0.36 if symbol else 0.26)), 400, 88)
    rise = size * (0.72 - 0.36 * 0.72) if symbol else 0  # A degree sign hangs from the top of the number.
    parts = [Text(unit, unit_face, look['soft'], along + size * 0.09, base - rise, shade=0.35)] if unit else []
    if unit and parts[0].box()[2] > WIDTH - SAFE_X:
        raise CardError('The number and its unit are too wide')
    if before:
        parts.append(Text(str(before).strip(), font('data', 60, 400, 88), look['soft'], x + 6, base - size * 0.72 - 44, shade=0.35))
    note_face = font('data', 52, 400, 100)
    notes = [Text(note, note_face, look['ink'], x + 4, base + 128, shade=0.4)] if note else []
    if notes and notes[0].box()[2] > WIDTH - SAFE_X:
        raise CardError('The line under the number is too long')
    backdrop = Backdrop(look, seconds, picture=picture, seed=seed, dim=0.5, soft=2.2)
    texts = [*letters, *parts, *notes]
    least = settle(backdrop, texts, style)

    def frame(at: float) -> np.ndarray:
        picture_now = backdrop.frame(at)
        for index, letter in enumerate(letters):
            along_now = ease_out((at + 0.10 - 0.035 * index) / 0.42)
            letter.draw(picture_now, along_now, 0, 26 * (1 - along_now))
        for part in parts:
            now = ease_out((at - 0.16) / 0.40)
            part.draw(picture_now, now, 14 * (1 - now) * (part is parts[0]), 0)
        if note:
            bar(picture_now, x + 6, base + 54, 120 * ease_out((at - 0.25) / 0.55), 4, look['accent'])
            notes[0].draw(picture_now, ease_out((at - 0.38) / 0.45))
        return picture_now

    film(output, seconds, frame)
    return _made('number_card', output, seconds, text=' '.join(filter(None, (before, text, unit, note))), contrast=least,
                 boxes=_boxes(texts), captions='keep')


# ---------------------------------------------------------------- quote (TX9)

_MARKS = str.maketrans({'“': '"', '”': '"', '„': '"', '«': '"', '»': '"', '‘': "'", '’': "'", '–': '-', '—': '-', '−': '-',
                        '\u00a0': ' ', '\u2009': ' ', '\u202f': ' ', '…': '...'})


def plain(text) -> str:
    """Text for comparing: one kind of quote mark and dash, single spaces, lower case."""
    return ' '.join(str(text or '').translate(_MARKS).lower().split())


def tokens(text) -> list[str]:
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", plain(text))


def quote_in(quote: str, sources) -> bool:
    """True when the quote's words stand in one of the sources, in this order with nothing between them."""
    said = tokens(quote)
    if not said:
        return False
    joined = ' ' + ' '.join(said) + ' '
    for source in ([sources] if isinstance(sources, (str, dict)) else sources or ()):
        body = source.get('text') if isinstance(source, dict) else source
        if joined in ' ' + ' '.join(tokens(body)) + ' ':
            return True
    return False


def said_by(quote: str, name: str, sources, near: int = 60) -> bool:
    """True when a source names this person (the surname is enough) within `near` words of the quote: his name anywhere
    in the article does not make the words his."""
    said, who = tokens(quote), tokens(name)[-1:]
    if not said or not who:
        return False
    for source in ([sources] if isinstance(sources, (str, dict)) else sources or ()):
        body = tokens(source.get('text') if isinstance(source, dict) else source)
        for at in range(len(body) - len(said) + 1):
            if body[at] == said[0] and body[at:at + len(said)] == said:
                around = body[max(0, at - near):at] + body[at + len(said):at + len(said) + near // 2]
                if any(word in (who[0], who[0] + "'s") for word in around):
                    return True
    return False


def phrases(quote: str) -> list[str]:
    """The quote cut where a speaker breathes: after punctuation, else before a joining word when a part is long.
    Joined with spaces they are the quote."""
    words = str(quote).split()
    parts, current = [], []
    for index, word in enumerate(words):
        left = len(words) - index - 1
        if (len(current) >= 6 and left >= 2
                and re.sub(r'\W', '', word.lower()) in ('and', 'or', 'but', 'because', 'that', 'which', 'when', 'who', 'if')):
            parts.append(current)
            current = []
        current.append(word)
        if len(current) >= 3 and left >= 3 and re.search(r'[,;:.!?—–]["”’]?$', word):
            parts.append(current)
            current = []
    if current:
        parts.append(current)
    return [' '.join(part) for part in parts]


def phrase_times(quote: str, words: list[dict], start: float = 0.0, end: float | None = None) -> list[float] | None:
    """When each phrase of the quote is said, counted from the card's start. words: {'word' or 'text', 'start'} of the
    narration, in the same seconds as start. None when the narration does not say these words."""
    heard = [(token, float(word['start'])) for word in words or () for token in
             tokens(word.get('word') if word.get('word') is not None else word.get('text'))]
    said = tokens(quote)
    stream = [token for token, _ in heard]
    for place in range(len(stream) - len(said) + 1):
        if stream[place:place + len(said)] == said and heard[place][1] >= start - 0.6 \
                and (end is None or heard[place][1] < end):
            times, count = [], 0
            for part in phrases(quote):
                times.append(round(max(0.0, heard[place + count][1] - start), 3))
                count += len(tokens(part))
            return times
    return None


def quote_card(quote: str, name: str, year, times, style: dict | None, output, *, sources, source_line: str,
               seconds: float | None = None, role: str = '', photo=None, seed: int = 0) -> dict | None:
    """A real quote, word for word, coming in phrase by phrase with the voice, with who said it and where it is printed.

    sources: the case file (text, a list of texts, or {'text'}); the quote's words must be in it or QuoteError is
    raised. source_line: what is printed as the source ('Wikipedia, "Dyatlov Pass incident"'); never empty.
    times: when each of phrases(quote) starts, from the card's start (phrase_times), or None to spread them.
    photo: a real picture of the speaker or the place only, dimmed behind the words; never a painted one."""
    if style is None:
        return None
    quote = ' '.join(str(quote or '').split()).strip('"“”\' ')
    low, high = get(style, 'long.text.quote_card.words', [8, 30])
    count = len(quote.split())
    if not low <= count <= high:
        raise QuoteError(f'A quote card takes {low}-{high} words; this has {count}')
    if not str(source_line or '').strip():
        raise QuoteError('A quote card must print its source')
    if not quote_in(quote, sources):
        raise QuoteError('These words are not in the sources')
    if name and not said_by(quote, name, sources):
        raise QuoteError(f'The sources do not name {name} beside these words')
    parts = phrases(quote)
    if times is None:
        length = float(seconds or read_seconds(quote, style) + 1)
        spoken = max(0.5, length - 2.0)
        done, times = 0, []
        for part in parts:
            times.append(done / count * spoken)
            done += len(part.split())
    times = [max(0.0, float(value)) for value in times]
    if len(times) != len(parts) or any(b < a for a, b in zip(times, times[1:])):
        raise CardError(f'{len(parts)} phrases need {len(parts)} times in order')
    if seconds is None:
        seconds = times[-1] + 0.36 * len(parts[-1].split()) + read_seconds(parts[-1], style)
    if times[-1] > seconds - 1.0:
        raise CardError('The last words would come as the card ends')
    look = look_of(style)
    words = quote.split()
    words[0], words[-1] = '“' + words[0], words[-1] + '”'
    owner = [index for index, part in enumerate(parts) for _ in part.split()]
    limit = WIDTH - 2 * SAFE_X - (60 if photo is None else 300)
    for size in range(88, 51, -4):
        face = font('words', size)
        rows = wrap(words, face, limit)
        if rows and len(rows) <= (4 if size > 72 else 5):
            break
    else:
        raise QuoteError('The quote does not fit a card')
    step = round(size * 1.34)
    credit = 166  # From the last line to the bottom of who said it.
    top = max(150, round(500 - (step * len(rows) + credit) / 2))
    hang = face.getlength('“')
    lines = []  # (phrase, Text)
    for row_number, row in enumerate(rows):
        x, y = SAFE_X + 20.0, top + size + row_number * step
        if row[0] == 0:
            x -= hang  # The opening mark hangs outside the text's edge.
        for phrase in sorted({owner[index] for index in row}):
            mine = [index for index in row if owner[index] == phrase]
            before = ' '.join(words[index] for index in row if index < mine[0])
            shift = face.getlength(before + ' ') if before else 0.0
            lines.append((phrase, Text(' '.join(words[index] for index in mine), face, look['ink'], x + shift, y, shade=0.45)))
    base = top + size + (len(rows) - 1) * step + 120
    who, x = [], SAFE_X + 20.0
    if name:
        who.append(Text(name.upper(), font('data', 40, 600, 100), look['ink'], x + 74, base, track=3, shade=0.4))
    detail = ' · '.join(part for part in (str(role or '').strip(), str(year or '').strip()) if part)
    if detail:
        who.append(Text(detail, font('data', 36, 400, 100), look['soft'], x + 74, base + 50, shade=0.4))
    printed = 'Source: ' + str(source_line).strip().rstrip('.')
    foot = Text(printed, font('data', 30, 400, 100), look['soft'], x, HEIGHT - SAFE_Y - 14, shade=0.4)
    if foot.box()[2] > WIDTH - SAFE_X or any(text.box()[2] > WIDTH - SAFE_X for text in who):
        raise CardError('The source line is too long')
    dim = get(style, 'long.text.quote_card.plate_dim', [0.4, 0.6])
    backdrop = Backdrop(look, seconds, picture=photo, seed=seed, dim=sum(dim) / 2, soft=1.2)
    texts = [text for _, text in lines] + who + [foot]
    least = settle(backdrop, texts, style)
    signed = max(0.3, times[-1] + 0.25)  # He is named as his last phrase starts, or with the first when it is his turn.

    def frame(at: float) -> np.ndarray:
        now = backdrop.frame(at)
        for phrase, text in lines:
            amount = ease_out((at - times[phrase] + 0.12) / 0.50)
            text.draw(now, amount, 0, 16 * (1 - amount))
        amount = ease_out((at - signed) / 0.55)
        if who:
            bar(now, x, base - 16, 50 * amount, 4, look['accent'])
        for text in who:
            text.draw(now, amount)
        foot.draw(now, ease_out((at - 0.35) / 0.6))
        return now

    film(output, seconds, frame)
    return _made('quote_card', output, seconds, reason='quote', text=quote, source=printed, contrast=least,
                 boxes=_boxes(texts), captions='hide', times=times)


# ---------------------------------------------------------------- timeline (MP4)

def parse_date(text) -> tuple[int, int, int] | None:
    """(year, month, day) of '23 January 1959', 'January 23, 1959', '26 February' (year 0), 'May 1959' (day 0) or
    '1959'. None when it is no date."""
    text = ' '.join(str(text or '').replace(',', ' ').split())
    names = '|'.join(MONTHS)
    for pattern, order in ((rf'(\d{{1,2}})(?:st|nd|rd|th)? ({names})(?: (\d{{4}}))?', 'dmy'),
                           (rf'({names}) (\d{{1,2}})(?:st|nd|rd|th)?(?: (\d{{4}}))?', 'mdy'), (rf'({names}) (\d{{4}})', 'my'),
                           (r'(\d{4})', 'y')):
        found = re.fullmatch(pattern, text, re.I)
        if found:
            parts = dict(zip(order, found.groups()))
            month = next((index + 1 for index, month in enumerate(MONTHS)
                          if month.lower() == str(parts.get('m', '')).lower()), 0)
            day = int(parts.get('d') or 0)
            if day > 31:
                return None
            return int(parts.get('y') or 0), month, day
    return None


def _days(date: tuple[int, int, int]) -> float:
    return date[0] * 365.25 + max(0, date[1] - 1) * 30.44 + date[2]


def timeline_card(dates: list[dict], current: int, seconds: float, style: dict | None, output, *, picture=None,
                  seed: int = 0) -> dict | None:
    """One line of time. dates: {'date': '1 February 1959', 'label': 'They pitch the tent', 'at': seconds from the
    card's start} in order. Those before `current` are already there, dimmed; from `current` on each comes in at its
    'at' (the spoken date) while the line draws on to it. A date not said yet is never shown. The gaps follow the real
    time between the dates, within limits, so a long silence in the story is a longer line."""
    if style is None:
        return None
    if not dates or not 0 <= current < len(dates):
        raise CardError('A timeline needs its dates and which one is current')
    parsed = [parse_date(row['date']) for row in dates]
    if any(date is None for date in parsed):
        raise CardError('A timeline date could not be read')
    order = [_days(date) for date in parsed]
    if any(b <= a for a, b in zip(order, order[1:])):
        raise CardError('The dates are not in order')
    look = look_of(style)
    gaps = [b - a for a, b in zip(order, order[1:])]
    longest = max(gaps, default=1) or 1
    places = [0.0]
    for gap in gaps:
        places.append(places[-1] + 540 + 250 * math.sqrt(gap / longest))
    line_y, nodes = 560, []
    big, small, says = font('data', 100, 560, 88), font('data', 48, 400, 88), font('words', 48)
    shown_year, first = None, current - 1 if current else current  # The line goes on from where it last stood.
    for index, (place, date, row) in enumerate(zip(places, parsed, dates)):
        year, month, day = date
        head = ' '.join(part for part in (str(day) if day else '', MONTHS[month - 1][:3].upper() if month else '') if part)
        texts = [Text(head or str(year), big, look['ink'], 0, line_y - 58, shade=0.4)]
        if head and year and (year != shown_year or index == first):
            texts.append(Text(str(year), small, look['soft'], texts[0].width + 20, line_y - 58, shade=0.4))
        shown_year = year or shown_year
        label = ' '.join(str(row.get('label') or '').split())
        rows = wrap(label.split(), says, 505) if label else []
        if rows is None or len(rows) > 4:
            raise CardError(f'The label is too long for a timeline: {label!r}')
        for number, line in enumerate(rows):
            texts.append(Text(' '.join(label.split()[index] for index in line), says, look['ink'], 0,
                              line_y + 106 + number * 62, shade=0.4))
        nodes.append({'x': place, 'texts': texts, 'at': float(row.get('at') or 0.0)})
    steps = []  # (time, node): when the camera leaves for each.
    for index in range(current, len(nodes)):
        steps.append((max(0.0, nodes[index]['at']), index))
    if any(b[0] - a[0] < 0.8 for a, b in zip(steps, steps[1:])):
        raise CardError('The dates come too close together to be shown one by one')
    if steps[-1][0] > seconds - 1.0:
        raise CardError('The last date would come as the card ends')
    move = 0.95
    rest = [560.0 if index == 0 else 930.0 for index in range(len(nodes))]  # Where on the screen the current one stands.
    home = [nodes[index]['x'] - rest[index] for index in range(len(nodes))]

    def camera(at: float) -> float:
        here = home[first]
        for when, index in steps:
            here += (home[index] - here) * ease_in_out((at - when + 0.80) / move)
        return here

    def head_of_line(at: float) -> float:
        here = nodes[first]['x']
        for when, index in steps:
            here += (nodes[index]['x'] - here) * ease_in_out((at - when + 0.80) / move)
        return here

    backdrop = Backdrop(look, seconds, picture=picture, seed=seed, dim=0.6, soft=5.0, side='')
    probes = []
    for index, node in enumerate(nodes):
        for text in node['texts']:
            probe = Text.__new__(Text)
            probe.__dict__.update(text.__dict__, x=rest[index] + text.x)
            probes.append(probe)
    least = settle(backdrop, probes, style)

    def frame(at: float) -> np.ndarray:
        now = backdrop.frame(at)
        view, tip = camera(at), head_of_line(at)
        lit = max([index for when, index in steps if at >= when - 0.12], default=first)
        start_x = nodes[0]['x'] - view if first == 0 else -10
        bar(now, start_x, line_y - 1.5, WIDTH - start_x + 10, 3, look['soft'], 0.22)  # Time goes on; nothing is on it yet.
        bar(now, start_x, line_y - 2, tip - view - start_x, 4, look['ink'], 0.75)
        for index, node in enumerate(nodes):
            x = node['x'] - view
            come = 1.0 if index < current else ease_out((at - node['at'] + 0.12) / 0.45)
            if come <= 0 or x < -700 or x > WIDTH + 50:
                continue
            after = next((when for when, later in steps if later == index + 1), None)
            faded = 0.0 if after is None else ease_in_out((at - after + 0.8) / move)
            if index < current and index != first:
                faded = 1.0
            elif index < current:
                faded = ease_in_out((at - steps[0][0] + 0.8) / move)
            strength = come * (1 - 0.62 * faded)
            edge = min(1.0, max(0.0, (x + 260) / 330))  # What leaves on the left fades before it is cut by the edge.
            dot(now, x + 8, line_y, 9 + 2 * (index == lit), look['accent'] if index == lit else look['ink'], come)
            for text in node['texts']:
                text.draw(now, strength * edge, x, 0)
        return now

    last = nodes[-1]
    view = home[-1]
    boxes = []
    for index in range(max(0, len(nodes) - 2), len(nodes)):
        for text in nodes[index]['texts']:
            left, top, right, bottom = text.box()
            shift = round(nodes[index]['x'] - view)
            boxes.append((left + shift, top, right + shift, bottom))
    if max(box[2] for box in boxes) > WIDTH - 60 or last['x'] - view > WIDTH - 300:
        raise CardError('The timeline runs off the screen')
    film(output, seconds, frame)
    return _made('timeline_card', output, seconds, reason='timeline', text=' / '.join(str(row['date']) for row in dates[: len(nodes)]),
                 contrast=least, boxes=boxes, captions='keep')


# ---------------------------------------------------------------- document (DC1)

def scan_edges(page: np.ndarray, most: float = 0.08) -> tuple[int, int, int, int]:
    """Left, top, right, bottom of the page inside the scanner's dark edges (at most 8% is cut from each side)."""
    small = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) > 95
    rows, columns = small.mean(axis=1), small.mean(axis=0)

    def cut(share) -> int:
        limit = int(len(share) * most)
        bad = [index for index in range(limit) if share[index] < 0.62]
        return bad[-1] + 3 if bad else 0

    return cut(columns), cut(rows), page.shape[1] - cut(columns[::-1]), page.shape[0] - cut(rows[::-1])


class Page:
    """A scan that can be shown at any size and place without shimmer (kept at several sizes)."""

    def __init__(self, page: np.ndarray, level: float = 1.0):
        page = cv2.copyMakeBorder(cv2.convertScaleAbs(page, alpha=level)[1:-1, 1:-1], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        self.high, self.wide = page.shape[:2]
        solid = np.full((self.high, self.wide), 255, np.uint8)
        solid[[0, -1], :] = solid[:, [0, -1]] = 0  # A dark, clear rim: the page's edge is smooth when it is turned.
        self.levels = [(page, solid)]
        while min(self.levels[-1][0].shape[:2]) > 500:
            half = (self.levels[-1][0].shape[1] // 2, self.levels[-1][0].shape[0] // 2)
            self.levels.append(tuple(cv2.resize(layer, half, interpolation=cv2.INTER_AREA) for layer in self.levels[-1]))
        small = cv2.copyMakeBorder(np.full((self.high // 8, self.wide // 8), 158, np.uint8), 40, 40, 40, 40,
                                   cv2.BORDER_CONSTANT, value=0)
        self.shadow = 255 - cv2.GaussianBlur(small, (0, 0), 11)

    @staticmethod
    def matrix(scale: float, angle: float, about: tuple[float, float], at: tuple[float, float]) -> np.ndarray:
        """Page point `about` lands on screen point `at`."""
        turn = math.radians(angle)
        a, b = scale * math.cos(turn), scale * math.sin(turn)
        return np.float64([[a, -b, at[0] - a * about[0] + b * about[1]], [b, a, at[1] - b * about[0] - a * about[1]]])

    def draw(self, frame: np.ndarray, matrix: np.ndarray, marks: np.ndarray | None = None) -> np.ndarray:
        """The frame with the page on it. marks: a picture of the page at a quarter of its size that is multiplied in."""
        near = matrix @ np.float64([[8, 0, -320], [0, 8, -320], [0, 0, 1]])
        near[:, 2] += (16, 22)  # The shadow falls down and to the right.
        shade = cv2.warpAffine(self.shadow, near, (WIDTH, HEIGHT), borderValue=255)
        frame = cv2.multiply(frame, cv2.merge([shade] * 3), scale=1 / 255)
        deep = min(len(self.levels) - 1, max(0.0, math.log2(1 / max(math.hypot(matrix[0, 0], matrix[1, 0]), 1e-6))))
        first = int(deep)
        picture, solid = self._warp(first, matrix)
        if deep - first > 0.02 and first + 1 < len(self.levels):
            other, faint = self._warp(first + 1, matrix)
            picture = cv2.addWeighted(picture, 1 - (deep - first), other, deep - first, 0)
            solid = cv2.addWeighted(solid, 1 - (deep - first), faint, deep - first, 0)
        if marks is not None:
            ink = cv2.warpAffine(marks, matrix @ np.float64([[4, 0, 0], [0, 4, 0], [0, 0, 1]]), (WIDTH, HEIGHT),
                                 borderMode=cv2.BORDER_REPLICATE)
            picture = cv2.multiply(picture, ink, scale=1 / 255)
        frame = cv2.multiply(frame, cv2.merge([255 - solid] * 3), scale=1 / 255)
        return cv2.add(frame, picture)

    def _warp(self, level: int, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        picture, solid = self.levels[level]
        grow = matrix @ np.float64([[self.wide / picture.shape[1], 0, 0], [0, self.high / picture.shape[0], 0], [0, 0, 1]])
        return cv2.warpAffine(picture, grow, (WIDTH, HEIGHT)), cv2.warpAffine(solid, grow, (WIDTH, HEIGHT))


def document_card(page, quote: str, seconds: float, style: dict | None, output, *, regions=None, at: float | None = None,
                  source_line: str = '', translated: str = '', sources=None, heading: float = 0.16, seed: int = 0,
                  highlight: bool | None = None) -> dict | None:
    """A real page: whole for a second, then a slow move down to the part that matters, with the quoted line set beside
    it in time with the voice.

    page: the scan. quote: the line to set beside it ('' for none, 18 words at most); with sources given it must be in
    them. translated: the original's language ('Russian') when the quote is a translation: the card says so.
    regions: where the line is on the page, one (left, top, right, bottom) in shares of the page for each printed line
    (locate_quote, or measured by a person). With them the camera settles there, and the line is marked when highlight is
    True (default: the style's long.documents.highlight.enabled). Without them nothing is marked: no guess.
    at: when the quoted line starts, from the card's start."""
    if style is None:
        return None
    quote = ' '.join(str(quote or '').split()).strip('"“”\' ')
    most = int(get(style, 'long.documents.pull_quote.max_words', 18))
    if len(quote.split()) > most:
        raise QuoteError(f'The line beside a page takes {most} words at most')
    if quote and sources is not None and not quote_in(quote, sources):
        raise QuoteError('These words are not in the sources')
    if quote and not str(source_line or '').strip():
        raise QuoteError('A quoted page must print its source')
    regions = [tuple(float(value) for value in region) for region in regions or ()]
    if any(not (0 <= a < c <= 1 and 0 <= b < d <= 1) for a, b, c, d in regions):
        raise CardError('A region is given in shares of the page, 0 to 1')
    look = look_of(style)
    scan = read_picture(page)
    left, top_, right, bottom_ = scan_edges(scan)
    tall_, wide_ = scan.shape[:2]
    scan = scan[top_:bottom_, left:right]
    regions = [(max(0.0, (a * wide_ - left) / (right - left)), max(0.0, (b * tall_ - top_) / (bottom_ - top_)),
                min(1.0, (c * wide_ - left) / (right - left)), min(1.0, (d * tall_ - top_) / (bottom_ - top_)))
               for a, b, c, d in regions]
    sheet = Page(scan, level=0.90)
    wide, high = sheet.wide, sheet.high
    marked = bool(regions) and bool(get(style, 'long.documents.highlight.enabled', False) if highlight is None else highlight)
    lean = (1.0 + 0.5 * (seed % 3) / 2) * (-1 if seed % 2 else 1)  # 1 to 1.5 degrees (DC4).
    whole = min(0.93 * HEIGHT / high, 0.86 * WIDTH / wide)
    column = 1130 if quote else 1500  # How wide the page is once the camera is close.
    close = max(whole * 1.02, column / wide)
    if quote and close > column / wide:  # A wide page: it stays beside the line, never under it.
        close = column / wide
        whole = min(whole, close * 0.98)
    centre = 40 + column / 2 if quote else WIDTH / 2
    text_x = 1262.0
    focus = (sum(region[1] + region[3] for region in regions) / (2 * len(regions))) if regions else None
    half = HEIGHT / 2 / close / high  # Half the screen, as a share of the page.
    settle_y = min(max(focus if focus is not None else max(heading + 0.10, half * 0.93), half * 0.86), 1 - half * 0.82)
    if half * 0.86 > 1 - half * 0.82:  # The page is lower than the screen: it stands in the middle.
        settle_y = 0.5
    begin = max(1.0, float(get(style, 'long.documents.whole_page_min_s', 1.0))) + 0.25
    travel = min(2.6, max(1.5, 0.32 * seconds))
    line_at = float(at) if at is not None else begin + travel * 0.72
    if quote and line_at > seconds - 1.0:
        raise CardError('The line would come as the card ends')
    texts = []
    if quote:
        words = quote.split()
        words[0], words[-1] = '“' + words[0], words[-1] + '”'
        for size in range(60, 37, -2):
            face = font('words', size)
            rows = wrap(words, face, WIDTH - text_x - 100)
            if rows and len(rows) <= 7:
                break
        else:
            raise QuoteError('The line does not fit beside the page')
        step = round(size * 1.34)
        top = round(490 - step * len(rows) / 2)
        for number, row in enumerate(rows):
            texts.append(Text(' '.join(words[index] for index in row), face, look['ink'],
                              text_x - (face.getlength('“') if number == 0 else 0), top + number * step, shade=0.3))
        base, small = top + (len(rows) - 1) * step + 84, font('data', 31, 400, 100)
        notes = ([f'Translated from {translated}'] if translated else []) + [str(source_line).strip()]
        for note in notes:
            split = wrap(note.split(), small, WIDTH - text_x - 100)
            if split is None or len(split) > 3:
                raise CardError('The source line is too long')
            for row in split:
                texts.append(Text(' '.join(note.split()[index] for index in row), small, look['soft'], text_x, base, shade=0.3))
                base += 42
        rule_y = top + (len(rows) - 1) * step + 38
        if base > CAPTION_TOP + 20:
            raise QuoteError('The line does not fit beside the page')
    backdrop = Backdrop(look, seconds, seed=seed, side='left')
    least = settle(backdrop, texts, style) if texts else 21.0
    mark_words = max(3, len(quote.split()))
    sweep = min(1.6, float(get(style, 'long.documents.highlight.s_per_word', 0.3)) * mark_words)
    spans = [region[2] - region[0] for region in regions]
    finished: list[np.ndarray] = []  # The marked page once the marker has stopped.

    def marks(at_now: float):
        gone = ease_in_out((at_now - line_at) / sweep)
        if not marked or gone <= 0:
            return None

        if gone >= 1 and finished:
            return finished[0]
        # In page space at a quarter of its size: soft, slightly uneven ends, as from a real marker.
        layer = np.zeros((high // 4, wide // 4), np.float32)
        left_over = gone * sum(spans)
        for (a, b, c, d), span in zip(regions, spans):
            share = min(1.0, max(0.0, left_over / span))
            left_over -= span
            if share > 0:
                grow = (d - b) * 0.08
                cv2.rectangle(layer, (round(a * wide / 4) - 2, round((b - grow) * high / 4)),
                              (round((a + (c - a) * share) * wide / 4) + 2, round((d + grow) * high / 4)), 1.0, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 0.8)[..., None]
        rest = 1 - 0.24 * ease_in_out(gone)  # The rest of the page steps back.
        made = np.uint8(255 * rest * (1 - layer) + np.float32(MARKER[::-1]) * layer)
        if gone >= 1:
            finished.append(made)
        return made

    def frame(at_now: float) -> np.ndarray:
        now = backdrop.frame(at_now)
        go = ease_in_out((at_now - begin) / travel)
        scale = (whole * (1 + 0.010 * at_now)) * (1 - go) + close * (1 + 0.006 * max(0.0, at_now - begin)) * go
        about = (wide / 2, high * (0.5 + (settle_y - 0.5) * go))
        spot = (WIDTH / 2 + (centre - WIDTH / 2) * go, HEIGHT / 2)
        now = sheet.draw(now, Page.matrix(scale, lean * (1 - 0.55 * go), about, spot), marks(at_now))
        if texts:
            amount = ease_out((at_now - line_at + 0.1) / 0.55)
            bar(now, text_x, rule_y, 90 * ease_out((at_now - line_at - 0.35) / 0.55), 4, look['accent'])
            for text in texts:
                text.draw(now, amount, 0, 14 * (1 - amount))
        return now

    film(output, seconds, frame)
    return _made('document_card', output, seconds, reason='document', text=quote, source=str(source_line), contrast=least,
                 boxes=_boxes(texts), captions='keep', highlighted=marked)


_OCR_SCRIPT = r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$wait = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-For($task, $type) { $made = $wait.MakeGenericMethod($type).Invoke($null, @($task)); $null = $made.Wait(20000); $made.Result }
$file = Wait-For ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:CARD_PAGE)) ([Windows.Storage.StorageFile])
$stream = Wait-For ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Wait-For ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Wait-For ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$found = Wait-For ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$row = 0
foreach ($line in $found.Lines) { foreach ($word in $line.Words) { $r = $word.BoundingRect
  "$row`t$($r.X)`t$($r.Y)`t$($r.Width)`t$($r.Height)`t$($word.Text)" }; $row++ }
'''


def page_words(page) -> list[dict]:
    """The printed words of a page and where they are, from the text reader built into Windows 10 and 11 (free, on this
    computer, nothing sent). [] when it is not there, does not know the language, or fails."""
    import base64
    import os
    path = Path(page).resolve()
    size = read_picture(path).shape
    try:
        done = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand',
                               base64.b64encode(_OCR_SCRIPT.encode('utf-16-le')).decode()],
                              env={**os.environ, 'CARD_PAGE': str(path)}, capture_output=True, timeout=60,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.TimeoutExpired):
        return []
    if done.returncode:
        log.info('The Windows text reader could not read %s', path.name)
        return []
    words = []
    for line in done.stdout.decode('utf-8', 'replace').splitlines():
        parts = line.split('\t', 5)
        try:
            row, x, y, wide, high = int(parts[0]), *(float(value.replace(',', '.')) for value in parts[1:5])
        except (ValueError, IndexError):
            continue
        words.append({'line': row, 'text': parts[5], 'box': (x / size[1], y / size[0], (x + wide) / size[1], (y + high) / size[0])})
    return words


def locate_quote(quote: str, words: list[dict]) -> list[tuple] | None:
    """The regions of a quote on a page (page_words), one for each printed line; None unless nearly every word (85%) is
    found there in order. A Russian page never matches an English quote: then nothing is marked."""
    import difflib
    said = tokens(quote)
    stream = [(token, word) for word in words or () for token in tokens(word['text'])]
    if len(said) < 3 or len(stream) < len(said) * 0.85:
        return None
    best, where = 0.0, None
    heads = [index for index, (token, _) in enumerate(stream) if token in said[:3]]
    for head in heads:
        start = max(0, head - 2)
        part = [token for token, _ in stream[start:start + len(said) + 3]]
        blocks = difflib.SequenceMatcher(None, said, part, autojunk=False).get_matching_blocks()
        same = sum(block.size for block in blocks) / len(said)
        if same > best + 1e-9:
            used = [block for block in blocks if block.size]
            best, where = same, (start + used[0].b, start + used[-1].b + used[-1].size)
    if best < 0.85 or where is None:
        return None
    lines: dict[int, list] = {}
    for _, word in stream[where[0]:where[1]]:
        lines.setdefault(word['line'], []).append(word['box'])
    return [(min(box[0] for box in row), min(box[1] for box in row), max(box[2] for box in row), max(box[3] for box in row))
            for _, row in sorted(lines.items())]


# ---------------------------------------------------------------- the ending (EN1-EN5)

def end_times(last_word: float, style: dict | None) -> dict | None:
    """When the video's end is on screen, from the end of its last word: the final story picture, then the bed, and the
    video's length. With no style None: today's tail stays."""
    if style is None:
        return None
    rule = get(style, 'long.end_screen', {}) or {}
    gap = 0.5
    tail = float(rule.get('tail_after_last_word_s', 19.0))
    low, high = rule.get('bed_range_s', [12, 20])
    # The genre may give a word here instead of seconds (unsolved_mystery: which picture it is), so only numbers count.
    held = rule.get('final_story_picture_s')
    held = 4.0 if not isinstance(held, (list, tuple)) or len(held) != 2 else min(max(4.0, float(held[0])), float(held[1]))
    bed = min(float(high), max(float(low), tail - gap - held))
    start = round(last_word + gap, 3)
    return {'picture': (start, round(start + held, 3)), 'bed': (round(start + held, 3), round(start + held + bed, 3)),
            'duration': round(start + held + bed, 3), 'bed_seconds': round(bed, 3),
            'music_fade': float(rule.get('music_fade_s', 4.0)), 'fade_curve': 'qsin'}


def end_source(pictures: list[dict], now: float, *, final=None, quiet: float = 60.0) -> dict | None:
    """The real picture the end bed is made from. pictures: {'file', 'end': when it was last on screen or None, 'kind',
    'person', 'width', 'height', 'painted'}. A wide place or landscape that was never shown comes first, then the one
    seen longest ago; never one of the last `quiet` seconds, the final story picture, a person, a page or a painting.
    None: the bed is then a plain dark plate."""
    fit = []
    for order, row in enumerate(pictures or ()):
        if (row.get('painted') or row.get('person') or row.get('is_person') or row.get('victim')
                or row.get('kind') in ('document', 'newspaper', 'map', 'portrait') or str(row['file']) == str(final or '')):
            continue
        wide, high = float(row.get('width') or 0), float(row.get('height') or 0)
        if not wide or not high:
            try:
                with Image.open(row['file']) as opened:
                    wide, high = opened.size
            except OSError:
                continue
        if wide / high < 1.2 or wide < 900 or (row.get('end') is not None and now - float(row['end']) < quiet):
            continue
        fit.append((row.get('end') is not None, float(row.get('end') or 0.0), order, row))
    return min(fit, key=lambda item: item[:3])[3] if fit else None


def end_bed(source, seconds: float, style: dict | None, output, *, seed: int = 0) -> dict | None:
    """The quiet moving background YouTube's end-screen elements lie on: a real picture out of focus and dark, drifting
    to the last frame, calm on the right two thirds. No text, no fade to black. source None, or a file that cannot be read:
    a dark plate, so the video always has its ending."""
    if style is None:
        return None
    low, high = get(style, 'long.end_screen.bed_range_s', [12, 20])
    if not low <= seconds <= high:
        raise CardError(f'The end bed is {low}-{high} s, not {seconds:.1f}')
    look = look_of(style)
    if source is not None and not isinstance(source, np.ndarray):
        try:
            source, name = read_picture(source), str(source)
        except (CardError, cv2.error):
            log.warning('The end bed has no picture: %s could not be read', source)
            source, name = None, ''
    else:
        name = ''
    # 0.45% of the frame a second for the whole time: slow enough for a background, never still.
    backdrop = Backdrop(look, seconds, picture=source, seed=seed, dim=0.55, soft=11.0, side='', travel=0.0045, level=54.0)
    film(output, seconds, backdrop.frame)
    return _made('end_bed', output, seconds, reason='end_bed', text='', boxes=[], captions='keep',
                 picture=name)


def end_shots(shots: list[dict], bed: dict | None, times: dict | None) -> list[dict]:
    """The chapter's shots with the ending put in: the shot on screen when the story ends is held to times['picture'][1]
    (full screen, no corner window), then the bed runs to the end. times: end_times in the shots' own seconds. Without a
    bed or a style the shots come back unchanged."""
    if not bed or not times:
        return shots
    start, cut = times['picture'][0], times['bed'][0]
    kept = [dict(shot) for shot in shots if shot['start'] < start - 1e-6 or shot.get('tail') and shot['start'] < cut - 1e-6]
    if not kept:
        return shots
    if kept[-1].get('tail'):
        kept[-1]['start'] = max(kept[-1]['start'], start) if len(kept) > 1 else kept[-1]['start']
        if len(kept) > 1:
            kept[-2]['end'] = kept[-1]['start']
    kept[-1].update(end=cut, corner=False)
    line = next((shot['line'] for shot in reversed(kept) if shot.get('line') is not None), 0)
    return kept + [{**card_shot(bed, cut, line, times['bed'][1]), 'end_bed': True}]


# ---------------------------------------------------------------- into the shot list

def card_shot(made: dict, start: float, line: int, end: float | None = None) -> dict:
    """A finished card as a shot of presenter.studio_shots: a clip with no corner window."""
    return {'start': round(float(start), 3), 'end': round(float(end if end is not None else start + made['seconds']), 3),
            'kind': 'clip', 'file': made['file'], 'skip': 0.0, 'corner': False, 'line': int(line), 'card': made['card'],
            'reason': made['reason'], 'text': made.get('text', ''), 'captions': made.get('captions', 'keep')}


def _real(shot: dict) -> dict:
    return shot['real'] if isinstance(shot.get('real'), dict) else {}


def _start_early(shots: list[dict], last: dict, at: float, by: float) -> bool:
    """The shot after `last` takes over at `at`, `by` seconds sooner, when it can: not the host (his face follows the voice), a
    held shot, a card or the ending, nor a clip that would run out. shots and last are changed in place."""
    place = next(number for number, shot in enumerate(shots) if shot is last) + 1
    after = shots[place] if place < len(shots) else None
    if after is None or after['kind'] == 'presenter' or after.get('chill') or after.get('tail') or after.get('card') \
            or after.get('reason') in ('dread', 'reveal'):
        return False
    if after['kind'] == 'clip':
        skip, length = float(after.get('skip') or 0.0), float((after.get('stock') or {}).get('duration') or 0.0)
        first = max(0.0, skip - by)
        if skip < by and (not length or first + after['end'] - at > length - 0.1):
            return False
        after['skip'] = round(first, 3)
    last['end'] = after['start'] = at
    return True


def insert_cards(shots: list[dict], cards: list[dict] | None, *, shortest: float = 1.2) -> list[dict]:
    """The shot list with its cards (card_shot) cut in. A shot under a card gives up that time; a piece left shorter
    than `shortest` joins the shot before, or the card. When a picture is seen on both sides of a card it comes back
    clearly closer ('framing', 'tight'), so it never reads as the same shot again (CT8). A card that would cut into a held
    chill or dread shot, the ending or another card is left out, and one over a real person's photo unless it is a quote
    card (his own words); so is one that would split a page. A card with 'until' (a number: where its sentence ends) is never
    kept past it. The input is unchanged; without cards it comes back as it is."""
    shots = [dict(shot) for shot in shots]
    for card in sorted(cards or (), key=lambda row: row['start']):
        start, end = float(card['start']), float(card['end'])
        under = [shot for shot in shots if shot['end'] > start + 1e-6 and shot['start'] < end - 1e-6]
        if not under or any(shot.get('chill') or shot.get('tail') or shot.get('card') or shot.get('reason') == 'dread' for shot in under):
            continue
        if card.get('card') != 'quote_card' and any(_real(shot).get('is_person') or _real(shot).get('victim') for shot in under):
            continue
        rest = under[-1]['end'] - end
        split = under[0] is under[-1] and start - under[0]['start'] >= shortest and rest >= shortest
        if split and _real(under[0]).get('kind') in ('document', 'newspaper', 'map'):
            continue
        if 0 < rest < shortest:
            if under[-1]['end'] <= float(card.get('until', math.inf)) + 0.1:
                end = under[-1]['end']
            elif not _start_early(shots, under[-1], end, rest):  # The next picture comes that much sooner, or there is no card.
                continue
        placed = []
        for shot in shots:
            if shot not in under:
                placed.append(shot)
                continue
            if shot is under[0]:
                before = start - shot['start']
                if before >= shortest or (before > 1e-6 and not placed):
                    placed.append({**shot, 'end': start})
                elif before > 1e-6:
                    placed[-1]['end'] = start
                placed.append({**card, 'start': start, 'end': end})
            if shot is under[-1] and shot['end'] > end + 1e-6:
                later = {**shot, 'start': end}
                if shot['kind'] == 'clip':  # Stock and filmed stills go on from where they would have been, never past their end.
                    first = float(shot.get('skip') or 0.0)
                    length = float((shot.get('stock') or {}).get('duration') or 0.0)
                    later['skip'] = first + end - shot['start']
                    if length:
                        later['skip'] = max(first, min(later['skip'], length - (shot['end'] - end) - 0.1))
                    later['skip'] = round(later['skip'], 3)
                if split and shot['kind'] != 'presenter' and not _real(shot).get('is_person') and not _real(shot).get('victim'):
                    later['framing'] = 1.0 if float(shot.get('framing') or 1.0) > 1.2 else 1.32
                    if shot['kind'] == 'picture':
                        later['tight'] = not shot.get('tight')
                placed.append(later)
        shots = placed
    return shots


def hide_captions(cues: list[dict], cards: list[dict] | None) -> list[dict]:
    """The subtitles without those whose words stand on a quote card at that moment (CP6). A cue that carries other
    words too is kept. The SRT file is written from the untouched list."""
    quotes = [(float(card['start']), float(card['end']), set(tokens(card.get('text')))) for card in cards or ()
              if card.get('captions') == 'hide']
    return [cue for cue in cues if not any(
        cue['start'] < end and cue['end'] > start and tokens(cue['text']) and set(tokens(cue['text'])) <= words
        for start, end, words in quotes)]


def map_card(*args, **options):
    """See cards_map.map_card (kept apart: it reads the map data)."""
    from .cards_map import map_card as draw
    return draw(*args, **options)
