"""How a story looks: one grade for every real photo, weather that only the story's own words can bring, a camera that stops.

Used for the shots of a told story (a shot's 'camera' has 'look': 'story', youtuber/moves.story_moves); everything else is
filmed the way it was. Three things made last night's video look cheap: holiday-blue photos beside grey ones, tall photos
between blurred bars, and a picture that was plainly a slide. So here

    picture = grade(picture, real)               # the photos of one story look as if one camera took them on one day
    camera = StoryCamera(file, move, seconds, real=...)      # .frame(seconds) -> 1920x1080 BGR, .close()

Nothing is drawn into a photo. Mist, rain and a lamp's flicker lie over it, faint, and only when the words said at that
moment have them (weather_of) or the lamp is really in the photo (lamp_of); a page and a person's photo get none of it.
"""
from __future__ import annotations

import logging
import math
import re

import cv2
import numpy as np

from . import parallax

log = logging.getLogger(__name__)
FPS, WIDTH, HEIGHT = 30, 1920, 1080

# ----- one grade --------------------------------------------------------------------------------------------------------

LUMA = (58.0, 92.0)  # Where the mean brightness of a photo in a dark story lies: brighter days are brought down to it.
CHROMA = 11.0  # The mean colourfulness (Lab) a photo keeps at most: a holiday-blue sky becomes a sky.
COOL = (-0.6, -2.6)  # The mean Lab a and b the photos are drawn toward, a third of the way.
SKY_TOP = 178.0  # White skies glare on a phone at night: the highlights roll off to here.


def grade(picture: np.ndarray, real: dict | None = None, *, person: bool = False, page: bool = False) -> np.ndarray:
    """One look for all photos of a story: calmer colours, evener brightness, soft highlights. A person's photo stays as it is
    and a page only loses its glare: their colours are part of the record."""
    if person:
        return picture
    small = cv2.resize(picture, (240, 135), interpolation=cv2.INTER_AREA)
    if page:
        mean = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
        return picture if mean <= 150 else cv2.convertScaleAbs(picture, alpha=150 / mean)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    colour = float(np.hypot(lab[..., 1], lab[..., 2]).mean())
    keep = 0.86 * min(1.0, CHROMA / max(colour, 1e-3)) ** 0.75
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean = float(grey.mean())
    target = min(LUMA[1], max(LUMA[0], mean * 0.72)) if mean > LUMA[0] else mean  # A night photo is not lifted.
    ramp = np.arange(256, dtype=np.float32) / 255
    low, high = 0.3, 4.0
    for _ in range(18):  # The curve that brings the photo to that brightness: a gamma with rounded highlights.
        gamma = (low + high) / 2
        curve = ramp ** gamma
        curve = curve * SKY_TOP / 255 * (1 + 0.36 * (1 - curve) * curve)
        now = float((curve[grey] * 255).mean())
        low, high = (gamma, high) if now > target else (low, gamma)
    lut = np.uint8(np.clip(curve * 255 + 3, 0, 255))
    out = cv2.LUT(picture, lut).astype(np.float32)
    level = out @ np.float32([0.114, 0.587, 0.299])
    apart = out - level[..., None]
    # The strongest colours give up the most: a postcard sky comes down, brown rock and green grass keep what they have.
    strong = np.abs(apart).max(axis=2, keepdims=True)
    out = level[..., None] + apart * (keep / (1 + (strong / 42) ** 2) ** 0.5)
    # The same cool cast for all, strongest in the shadows; a photo without colour (an old print) keeps none.
    if colour > 1.5:
        shade = np.clip(1 - level / 150, 0, 1)[..., None]
        out += shade * np.float32([5.0, 1.5, -3.0]) + np.float32([1.2, 0.0, -1.2])
    return np.uint8(np.clip(out, 0, 255))


# ----- night ----------------------------------------------------------------------------------------------------------------

# "Just after midnight, the night of the return flight": the scene, or the sentence itself, says that it is night.
_NIGHT_SCENE = re.compile(r"\b(?:nights?|midnight|after dark|(?:1[01]|[1-4]) ?(?:a\.?m\b|o'clock at night)|(?:1[01]|9) ?p\.?m\b)", re.I)
_NIGHT_LINE = re.compile(r"\b(?:(?:past|after|before|at|till|until|to be) midnight|(?:middle|dead) of the night|that night|(?:all|through the) night|in the dark|out of the dark|it(?:'s|\u2019s| is| was) (?:already |still )?(?:dark|night)"
                         r"|(?:one|two|three|four|[1-4]) in the morning)\b", re.I)
_NOT_NIGHT = re.compile(r"\b(?:mornings?|afternoons?|noon|midday|by day|daylight|days? (?:and|to|until)|evening)\b", re.I)
FILM_RANGE = 90.0          # Grey levels between the dark and the light of a film that are always kept apart as they were.
NIGHT_LUMA = (43.0, 52.0)  # The mean brightness of a night: dark, and still a picture on a phone.


def is_night(line: str = '', when: str = '') -> bool:
    """The line happens at night: its own words say so, or the time of its scene does and names no other."""
    return bool(_NIGHT_LINE.search(line or '') or _NIGHT_SCENE.search(when or '') and not _NOT_NIGHT.search(when or ''))


PHOTO_RANGE = 90.0  # The least distance between the dark and the bright of a photo that night() spreads.


def night(picture: np.ndarray, *, even: bool = False) -> np.ndarray:
    """Day for night: a place photographed at noon as it lies in moonlight. Bright sky and sand come down, the shadows stay open, the colours
    go and a cold blue comes. "He's down on it safe in the middle of the night" had a sunny desert. Never for a person's photo or a page.
    What was dark is nearly black and what was bright shines: with a straight curve a white parachute was as grey (89 of 255) as the ground
    under it, and on a phone the bomber could not be told from its sky (measured on ten night photos of a video, 30 December 2026).
    even: that straight curve, which moonlit() lays its own on."""
    out = picture.astype(np.float32)
    level = out @ np.float32([0.114, 0.587, 0.299])
    low, top = (float(value) for value in np.percentile(cv2.resize(level, (240, 135), interpolation=cv2.INTER_AREA), (3, 97)))
    low = max(0.0, min(low, top - PHOTO_RANGE))   # An even sheet of sand stays even.
    sky = np.minimum(1.0, np.linspace(0.74, 1.12, picture.shape[0], dtype=np.float32))[:, None]  # Darker at the top.
    if even:
        dim = 78.0 * np.clip(level / max(60.0, top), 0, 1.25) ** 1.15 * sky + 10
    else:
        dim = 110.0 * np.clip((level - low) / max(60.0, top - low), 0, 1.65) ** 1.4 * sky + 11
    mean = float(dim.mean())
    dim *= min(NIGHT_LUMA[1], max(NIGHT_LUMA[0], mean)) / max(mean, 1.0)
    colour = (out - level[..., None]) * (dim / np.maximum(level, 1))[..., None] * 0.35
    return np.uint8(np.clip(dim[..., None] * np.float32([1.22, 1.0, 0.80]) + colour, 0, 255))


MOON_TOP = 178.0  # The brightest clouds of a moonlit thumbnail.
HALOS = 2.0  # A photo grainier than this was sharpened by whoever scanned it: clean ones of bombers measure 1.2 to 1.9, such scans 2.1 to 3.8.


def moonlit(picture: np.ndarray) -> np.ndarray:
    """night() for a thumbnail: black shapes against moonlit clouds. In the video's even dark the bomber of "12 PAST MIDNIGHT" could not be
    told from the sky on a phone, and every real photo of it was turned down as having nothing lit in it."""
    out = night(picture, even=True).astype(np.float32)
    level = out @ np.float32([0.114, 0.587, 0.299])
    wide = max(1.5, picture.shape[1] / 420)
    grainy = float(np.median(np.abs(level - cv2.GaussianBlur(level, (0, 0), wide))))
    base = level
    if grainy > HALOS:
        # A small old scan that somebody sharpened has a white line along every edge: under the curve a bomber was drawn in glowing outlines,
        # like a negative. Lines thinner than that are laid flat; a star on a wing is wider, and stays.
        thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(1.6 * wide) + 1,) * 2)
        base = cv2.GaussianBlur(level, (0, 0), 0.5 * wide)
        base = np.minimum(base, cv2.morphologyEx(base, cv2.MORPH_OPEN, thin) + 4)
        base = np.maximum(base, cv2.morphologyEx(base, cv2.MORPH_CLOSE, thin) - 6)
    low, high = np.percentile(cv2.resize(base, (240, 135), interpolation=cv2.INTER_AREA), (10, 98))
    # The curve is laid on the shapes, not on the grain of a small old photo: stretched with them it lay over the plane like sand. Smoothed only
    # as far as the photo is grainy (a sharp one of a bomber measured 1.2, one of 500 pixels blown up 2.5): more, and a small plane is a blot.
    shapes = base
    for _ in range(2):
        shapes = cv2.bilateralFilter(shapes, 0, float(np.clip(5.0 + 9.0 * (grainy - 1.1), 5.0, 17.0)), wide)
    grain = np.clip(level - shapes, -6, 6) * (0.4 if grainy > HALOS else 1.0)
    want = 14 + (MOON_TOP - 14) * np.clip((shapes - low) / max(float(high - low), 12.0), 0, 1.15) ** 1.5 + grain
    want = np.maximum(want, 6)
    return np.uint8(np.clip(out * (want / np.maximum(level, 1))[..., None], 0, 255))


class NightFilm:
    """Film shot by day as it would lie in moonlight: night() for something that moves. The light is measured once, or the whole sky would
    flicker with every cloud: on `ahead`, pictures from all over the shot, or on the first one. A bomber flew out of a white cloud into a grey
    sky, and measured on the cloud alone the rest of the shot was nearly black (mean 32)."""

    def __init__(self, film, ahead=()):
        self.film, self.table, self.sky = film, None, None
        self.ahead = [cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) for picture in ahead]

    def frame(self, at: float) -> np.ndarray:
        picture = self.film.frame(at)
        level = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        if self.table is None:
            small = np.stack([cv2.resize(one, (240, 135), interpolation=cv2.INTER_AREA) for one in self.ahead or [level]]).astype(np.float32)
            low, top = np.percentile(small, (3, 97))
            low = min(float(low), float(top) - FILM_RANGE)   # A flat grey sky stays flat: stretched, it is only grain.
            # Old film is grey in grey: with a photo's curve the bomber of the first shot could hardly be told from its clouds.
            curve = 100.0 * np.clip((np.arange(256, dtype=np.float32) - max(0.0, low)) / max(60.0, float(top) - max(0.0, low)), 0, 1.3) ** 1.7 + 10
            sky = np.minimum(1.0, np.linspace(0.74, 1.12, level.shape[0], dtype=np.float32))[:, None]
            mean = float((curve[small.astype(np.uint8)] * cv2.resize(sky, (1, 135))[:, :1]).mean())
            self.table = curve * (min(NIGHT_LUMA[1], max(NIGHT_LUMA[0], mean)) / max(mean, 1.0))
            self.sky = np.repeat(sky, level.shape[1], axis=1)
        dim = cv2.multiply(cv2.LUT(level, self.table), self.sky)
        return cv2.convertScaleAbs(cv2.merge([dim * 1.22, dim, dim * 0.80]))

    def close(self) -> None:
        self.film.close()


# ----- the weather the words bring ------------------------------------------------------------------------------------------

_NOT = r"(?<!no )(?<!without )(?<!not )(?<!never )(?<!stopped )"
_RAIN = re.compile(r'\b' + _NOT + r'(?:rain(?:ing|y|ed)?|downpour|drizzl\w+|pouring down)\b', re.I)
_MIST = re.compile(r'\b' + _NOT + r'(?:mist(?:y|s)?|fog(?:gy|s)?|haze|hazy|spray|blizzard|(?:poor|bad|rough|foul|dirty) weather|weather (?:was|is|got|turned|had turned) (?:poor|bad|rough|foul|worse)|gales?|storms?|'
                   r'stormy|rough (?:sea|weather)|heavy seas?)\b', re.I)
_CLEAR = re.compile(r"\b(?:clear (?:sky|skies|day|night|morning|evening|weather)|(?:sky|skies|weather|night|day|air) (?:was|were|is|had been|stayed|turned) (?:clear|fine|calm)|sunny|sunshine|bright (?:day|morning)|calm (?:day|weather|sea)|"
                    r"(?:fog|mist|rain|storm) (?:had )?(?:lifted|cleared|stopped|passed|ended))\b", re.I)


def weather_of(said: str, scene: str = '') -> str:
    """'rain', 'mist' or '': what the words said over a picture put in its air. What the sentence says counts first, then the
    scene's own place and time line; clear weather in either means none."""
    for text in (said, scene):
        text = str(text or '')
        if _CLEAR.search(text):
            return ''
        if _RAIN.search(text):
            return 'rain'
        if _MIST.search(text):
            return 'mist'
    return ''


def _cloud(seed: int, wide: int, high: int, grain: int) -> np.ndarray:
    """Soft noise that joins at its left and right edges, 0..1, so that it can drift for ever."""
    rng = np.random.default_rng(seed)
    out = np.zeros((high, wide), np.float32)
    for step, share in ((grain, 1.0), (grain // 2, 0.55), (grain // 4, 0.25)):
        cells = rng.random((max(3, high // max(2, step // 2) + 2), max(4, wide // step)), np.float32)
        cells = np.hstack([cells, cells[:, :1]])
        big = cv2.resize(cells, (wide + wide // cells.shape[1], high), interpolation=cv2.INTER_CUBIC)[:, :wide]
        out += share * big
    across = 48  # The seam: the last columns become the first ones.
    blend = np.linspace(0, 1, across, dtype=np.float32)[None, :]
    out[:, -across:] = out[:, -across:] * (1 - blend) + out[:, :1] * blend
    out = cv2.GaussianBlur(out, (0, 0), 3)
    return (out - out.min()) / max(1e-6, float(np.ptp(out)))


class Mist:
    """Two thin veils that drift at different speeds, thickest at the horizon and nothing at the bottom of the screen."""

    def __init__(self, picture: np.ndarray, seed: int, horizon: float = 0.55, strength: float = 0.20):
        small = (WIDTH // 8, HEIGHT // 8)
        self.veils = [np.hstack([veil, veil[:, :small[0] + 2]]) for veil in
                      (_cloud(seed + number, small[0] * 2, small[1], grain) for number, grain in enumerate((96, 60)))]
        rows = np.linspace(0, 1, small[1], dtype=np.float32)
        self.band = (np.exp(-((rows - horizon) / 0.24) ** 2) * strength)[:, None]
        # The photo's own light, a little brighter than its middle: mist never glows.
        light = np.percentile(cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA).reshape(-1, 3), 82, axis=0)
        self.light, self.white = np.float32(light) * 0.9 + 12, None

    def over(self, frame: np.ndarray, at: float) -> np.ndarray:
        wide, high = WIDTH // 8, HEIGHT // 8
        amount = 0.0
        for veil, speed, share in zip(self.veils, (2.6, 4.6), (0.6, 0.5)):  # Screen pixels / 8 a second.
            shift = (at * speed) % (veil.shape[1] - wide - 2)
            moved = cv2.warpAffine(veil, np.float32([[1, 0, -shift], [0, 1, 0]]), (wide, high), borderMode=cv2.BORDER_REPLICATE)
            amount = amount + share * np.clip(moved * 1.7 - 0.55, 0, 1)
        alpha = cv2.resize(np.float32(np.clip(amount * self.band, 0, 0.6)), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        if self.white is None:
            self.white = np.empty_like(frame)
            self.white[:] = np.uint8(np.clip(self.light, 0, 255))
        return cv2.blendLinear(frame, self.white, 1 - alpha, alpha)


class Rain:
    """Thin, faint streaks in two depths, falling fast and never in step: seen on a second look."""

    def __init__(self, seed: int, strength: float = 0.10):
        rng = np.random.default_rng(seed)
        self.sheets = []
        for count, length, thick, blur, fall in ((1500, 26, 1, 0.8, 1300.0), (260, 60, 2, 2.2, 2100.0)):
            sheet = np.zeros((HEIGHT, WIDTH), np.uint8)
            for _ in range(count):
                x, y = int(rng.integers(0, WIDTH)), int(rng.integers(0, HEIGHT))
                long, tone = int(length * rng.uniform(0.6, 1.3)), int(rng.integers(90, 255))
                for turn in (0, -HEIGHT):  # It joins at the top and the bottom.
                    cv2.line(sheet, (x, y + turn), (x - long // 7, y + turn + long), tone, thick, cv2.LINE_AA)
            self.sheets.append((cv2.convertScaleAbs(cv2.GaussianBlur(sheet, (0, 0), blur), alpha=strength), fall))

    def over(self, frame: np.ndarray, at: float) -> np.ndarray:
        for number, (sheet, fall) in enumerate(self.sheets):
            down = int(at * fall) % HEIGHT
            side = int(at * fall / 7 + 611 * number * (int(at * fall) // HEIGHT)) % WIDTH  # Another place every fall.
            moved = np.roll(sheet, (down, -side), axis=(0, 1))
            frame = cv2.add(frame, cv2.merge([moved, cv2.convertScaleAbs(moved, alpha=0.96), cv2.convertScaleAbs(moved, alpha=0.9)]))
        return frame


def lamp_of(picture: np.ndarray) -> dict | None:
    """{'x', 'y', 'size'} (0..1) of the one lit lamp in a photo, or None: a small, warm, bright spot with dark around it. A sun
    in a sky, a white wall and a page are none."""
    high, wide = picture.shape[:2]
    size = (320, max(2, round(320 * high / wide)))
    small = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    blue, green, red = (small[..., number].astype(np.float32) for number in range(3))
    grey = 0.114 * blue + 0.587 * green + 0.299 * red
    if float(grey.mean()) > 112:
        return None  # By day a lamp's light does not play on anything.
    warm = ((red > 205) & (red - blue > 58) & (green > 120)).astype(np.uint8)
    count, names, boxes, middles = cv2.connectedComponentsWithStats(cv2.dilate(warm, np.ones((3, 3), np.uint8)))
    spots = sorted(((int(boxes[number][4]), number) for number in range(1, count)), reverse=True)
    if not spots or not 14 <= spots[0][0] <= size[0] * size[1] * 0.02:
        return None
    if len(spots) > 1 and spots[1][0] > spots[0][0] * 0.4:
        return None  # Many bright places: a sunset on water, a street.
    area, number = spots[0]
    x, y = middles[number]
    reach = max(6.0, math.sqrt(area) * 2.2)
    away = np.hypot(*np.meshgrid(np.arange(size[0]) - x, np.arange(size[1]) - y))
    ring = grey[(away > reach) & (away < reach * 1.8)]
    if ring.size == 0 or float(np.median(ring)) > 95:
        return None
    return {'x': float(x) / size[0], 'y': float(y) / size[1], 'size': reach / size[0]}


def flicker(at: float, seed: int = 0) -> float:
    """The light of an oil lamp around its usual level, about -1..1: slow breaths with small quick ones on top."""
    turn = seed % 97
    return 0.55 * math.sin(2.3 * at + turn) * math.sin(0.71 * at + 2 * turn) + 0.3 * math.sin(7.9 * at + turn) * math.sin(1.3 * at) \
        + 0.15 * math.sin(17.0 * at + 3 * turn)


# ----- filming ----------------------------------------------------------------------------------------------------------

def _vignette() -> np.ndarray:
    x, y = np.meshgrid(np.linspace(-1, 1, WIDTH, dtype=np.float32), np.linspace(-1, 1, HEIGHT, dtype=np.float32))
    fall = 1 - 0.30 * np.clip(np.hypot(x * 0.92, y * 0.80) - 0.42, 0, 1) ** 1.4
    return np.ascontiguousarray(fall.astype(np.float32))


def clock(move: dict, seconds: float) -> np.ndarray:
    """How far along its way (0..1) the camera is at every frame. It starts at full pace (a cut lands on a moving picture),
    slows to a stop before each lock ([from, to] in seconds: the held silence), and goes on as slowly as it stopped."""
    count = max(2, round(seconds * FPS) + 1)
    at = np.arange(count) / FPS
    pace = np.ones(count)
    for start, end in move.get('locks') or ():
        ease_in, ease_out = 1.1, 1.4
        before = np.clip((start - at) / ease_in, 0, 1)
        after = np.clip((at - end) / ease_out, 0, 1)
        gate = np.where(at < start, before, np.where(at > end, after, 0.0))
        pace *= gate * gate * (3 - 2 * gate)
    settle = min(1.0, seconds / 4) if move.get('settle') else 0.0
    if settle:
        gate = np.clip((seconds - at) / settle, 0.12, 1)
        pace *= gate
    gone = np.concatenate([[0.0], np.cumsum((pace[1:] + pace[:-1]) / 2)])
    return gone / max(gone[-1], 1e-9) if gone[-1] > 0 else gone


class StoryCamera:
    """One real photo of a told story, filmed. move: moves.story_moves' dict. The picture fills the screen, always: a tall one is
    travelled over from top to bottom or back. frame(at) and close() as presenter.Still."""

    def __init__(self, path, move: dict, seconds: float, *, real: dict | None = None, levels: bool = False):
        from . import moves  # Here: moves opens this module's camera.
        import longedit
        self.move, self.seconds = move, max(0.1, float(seconds))
        person, page = longedit.real_person(real), longedit.real_page(real)
        picture = moves.read_picture(path)
        if real is None and levels:
            import presenter
            picture = presenter.stretch_levels(picture)
        # The skyline is looked for in the photo as it is: the grade takes contrast away.
        layers = parallax.split(picture) if move.get('depth') and not (person or page) else None
        picture = grade(picture, real, person=person, page=page)
        if move.get('night') and real and not (person or page):
            picture = night(picture)
        high, wide = picture.shape[:2]
        self.ground = self.cover = None
        if move.get('stage') == 'print':  # A person whose face would not fit: the whole photo, as a print, over the scene before it.
            self.ground = ground_of(move.get('ground'))
            picture, self.cover = print_layers(picture)
            if self.ground is None:   # Nothing to lie over: the near-black table.
                picture, self.cover = on_table(picture, self.cover), None
            high, wide = picture.shape[:2]
        self.depth = parallax.Depth(picture, layers) if layers else None
        self.open = bool(layers and layers.get('open'))
        self.path = fit_path(move['depth'] if layers else move, wide, high)
        self.along = clock(move, self.seconds)
        # Everything that moves by itself (clouds, mist) stands still with the camera in the held silence.
        self.alive = self.along * self.seconds
        self.picture = None
        if self.depth is None:
            tight = float(self.path[:, 2].min())
            scale = min(1.12 * WIDTH / tight, 4000 / wide)
            if scale > 1:  # Enlarged once and properly, with the light sharpening every still gets.
                big = cv2.resize(picture, (round(wide * scale), round(high * scale)), interpolation=cv2.INTER_LANCZOS4)
                self.picture = cv2.addWeighted(big, 1.3, cv2.GaussianBlur(big, (0, 0), 1.4), -0.3, 0)
            else:
                scale = max(scale, 1e-3)
                self.picture = cv2.resize(picture, (round(wide * scale), round(high * scale)), interpolation=cv2.INTER_AREA) if scale < 0.98 else picture
            self.scale = self.picture.shape[1] / wide
            if self.cover is not None:
                self.cover = cv2.resize(self.cover, (self.picture.shape[1], self.picture.shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            soft = lambda image: cv2.addWeighted(image, 1.35, cv2.GaussianBlur(image, (0, 0), 1.1), -0.35, 0)  # noqa: E731
            self.depth.land = cv2.merge([*cv2.split(soft(self.depth.land[..., :3])), self.depth.land[..., 3]])
        life = move.get('life') or {}
        seed = int(life.get('seed') or 0)
        self.veil = None
        if not (person or page):
            # Only where a sky was found: it does not rain on a book or in a room.
            if life.get('weather') == 'mist' and layers:
                self.veil = Mist(picture, seed, horizon=layers['horizon'])
            elif life.get('weather') == 'rain' and layers:
                self.veil = Rain(seed)
        self.lamp = lamp_of(picture) if life.get('lamp') and not (person or page) else None
        self.seed = seed
        self.shade = _vignette() if not (person or page) else None
        if self.shade is not None:
            self.rest, self.black = 1 - self.shade, np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        if self.lamp:
            x, y = np.meshgrid(np.arange(WIDTH // 4, dtype=np.float32), np.arange(HEIGHT // 4, dtype=np.float32))
            self.places = (x * 4 + 2, y * 4 + 2)
        self.ending = move.get('ending')

    def window(self, share: float) -> tuple[float, float, float]:
        place = share * (len(self.path) - 1)
        low = min(int(place), len(self.path) - 2)
        return tuple(self.path[low] + (self.path[low + 1] - self.path[low]) * (place - low))

    def frame(self, at: float) -> np.ndarray:
        number = min(max(0.0, at * FPS), len(self.along) - 1)
        low = min(int(number), len(self.along) - 2)
        share = float(self.along[low] + (self.along[low + 1] - self.along[low]) * (number - low))
        alive = share * self.seconds
        left, top, across = self.window(share)
        if self.depth is not None:
            deep, wide = self.move['depth'], self.depth.wide
            forward, side = (float(deep[name][0]) + (float(deep[name][1]) - float(deep[name][0])) * share for name in ('forward', 'side'))
            frame = self.depth.view((left, top, across), forward=forward, side=side * wide,
                                    drift=(self.move.get('drift') or 0.0) * wide * alive if self.open else 0.0,
                                    aim=float(self.move.get('aim', [0.5, 0.5])[0]))
        else:
            step = across * self.scale / WIDTH
            matrix = np.float64([[step, 0, left * self.scale + 0.5 * step - 0.5], [0, step, top * self.scale + 0.5 * step - 0.5]])
            frame = cv2.warpAffine(self.picture, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
            if self.cover is not None:
                over = cv2.warpAffine(self.cover, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                frame = cv2.blendLinear(frame, self._behind(share), over, 1 - over)
        if self.lamp:
            frame = self._lit(frame, alive if self.move.get('locks') else at, left, top, across)
        if self.veil is not None:
            frame = self.veil.over(frame, alive)
        if self.shade is not None:
            frame = cv2.blendLinear(frame, self.black, self.shade, self.rest)
        if self.ending:
            frame = self._leave(frame, at)
        return frame

    def _behind(self, share: float) -> np.ndarray:
        """The scene behind a print. It is further away, so it moves less than the print and a little to the side."""
        first, last = float(self.path[0][2]), float(self.path[-1][2])
        size = 1 - GROUND_ROOM * (0.35 + 0.35 * (share if last < first else 1 - share))
        across, tall = WIDTH * size, HEIGHT * size
        left, top = (WIDTH - across) * (0.15 + 0.7 * share), (HEIGHT - tall) * 0.5
        step = size * self.ground.shape[1] / WIDTH
        scale = self.ground.shape[1] / WIDTH
        matrix = np.float64([[step, 0, left * scale + 0.5 * step - 0.5], [0, step, top * scale + 0.5 * step - 0.5]])
        return cv2.warpAffine(self.ground, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def _lit(self, frame, at, left, top, across):
        """The lamp in the photo breathes: its own light, a few percent up and down, on what is near it."""
        level = 0.10 * flicker(at, self.seed)
        high, wide = (self.depth.high, self.depth.wide) if self.depth else (self.picture.shape[0] / self.scale, self.picture.shape[1] / self.scale)
        x, y = (self.lamp['x'] * wide - left) * WIDTH / across, (self.lamp['y'] * high - top) * WIDTH / across
        reach = self.lamp['size'] * wide * WIDTH / across * 3.2
        fall = np.exp(-(((self.places[0] - x) ** 2 + (self.places[1] - y) ** 2) / (reach * reach)))
        gain = cv2.resize(np.uint8(np.clip(abs(level) * fall * 255, 0, 255)), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        change = cv2.multiply(frame, cv2.merge([gain] * 3), scale=1 / 255)
        return cv2.add(frame, change) if level > 0 else cv2.subtract(frame, change)

    def _leave(self, frame, at):
        """After the story the same picture stays and grows quiet, so that the end screen's own pictures can lie on it. It is
        still a place, never a grey plate: half its light, and its detail softened."""
        start, takes = float(self.ending['at']), float(self.ending.get('takes', 3.5))
        done = min(1.0, max(0.0, (at - start) / takes))
        if done <= 0:
            return frame
        done = done * done * (3 - 2 * done)
        small = cv2.resize(frame, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
        soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), 0.5 + 2.6 * done), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
        return cv2.addWeighted(frame, (1 - done) * (1 - 0.42 * done), soft, done * (1 - 0.42 * done), 0)

    def close(self) -> None:
        self.picture = self.depth = self.veil = None


PRINT_ENLARGE = 2.7  # A photo is not blown up further than this on the table: a dead airman's portrait was 250 pixels wide.
PRINT_EDGE = 0.009   # Its white edge, as a share of the screen's height.


PRINT_TALL = 0.775   # A tall photo's share of the screen's height: with the camera nearer it still ends above the subtitles.
GROUND_ROOM = 0.12   # How much larger than the screen the scene behind a print is, for its own slow move.
GROUND_LUMA = 32.0   # Its mean brightness: felt, not watched. The face is the picture.


def ground_of(spec: dict | None) -> np.ndarray | None:
    """The scene a print lies over: the picture ('file') or the moment of film ('at' seconds) that was shown just before it, out of
    focus and dark. None when there is none or it cannot be read."""
    if not spec or not spec.get('file'):
        return None
    from . import moves
    try:
        if spec.get('at') is None:
            picture = moves.read_picture(spec['file'])
        else:
            film = cv2.VideoCapture(str(spec['file']))
            try:
                film.set(cv2.CAP_PROP_POS_MSEC, 1000 * float(spec['at']))
                good, picture = film.read()
            finally:
                film.release()
            if not good:
                return None
        high, wide = picture.shape[:2]
        across, tall = (wide, round(wide * HEIGHT / WIDTH)) if high * WIDTH >= wide * HEIGHT else (round(high * WIDTH / HEIGHT), high)
        left, top = (wide - across) // 2, round((high - tall) * 0.4)
        small = cv2.resize(picture[top:top + tall, left:left + across], (480, 270), interpolation=cv2.INTER_AREA)
        if spec.get('night'):
            small = night(small)
        soft = cv2.GaussianBlur(small, (0, 0), 5.5).astype(np.float32)
        grey = soft.mean(axis=2, keepdims=True)
        soft = grey + (soft - grey) * 0.55                      # A colour is a hint here.
        x, y = np.meshgrid(np.linspace(-1, 1, 480, dtype=np.float32), np.linspace(-1, 1, 270, dtype=np.float32))
        soft *= (1 - 0.45 * np.clip(np.hypot(x, y * 0.9), 0, 1.3) ** 2)[..., None]
        soft *= GROUND_LUMA / max(6.0, float(soft.mean()))
        soft = np.where(soft > 60, 60 + (soft - 60) * 0.35, soft)   # A white sky is no lamp behind his head.
        big = cv2.resize(soft, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
        big += np.random.default_rng(7).normal(0, 1.1, (HEIGHT, WIDTH, 1)).astype(np.float32)   # Without it a dark slope shows its steps.
        return np.uint8(np.clip(big, 0, 255))
    except (RuntimeError, OSError, cv2.error):
        log.warning('The scene behind a print could not be made: %s', spec.get('file'), exc_info=True)
        return None


def as_print(picture: np.ndarray) -> np.ndarray:
    """A photo that cannot fill the screen, whole, on a near-black ground with a soft shadow: a print on a table, not a
    picture between two blurred copies of itself."""
    return on_table(*print_layers(picture))


def on_table(picture: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """print_layers' print on the near-black table."""
    high, wide = picture.shape[:2]
    x, y = np.meshgrid(np.linspace(-1, 1, 240, dtype=np.float32), np.linspace(-1, 1, 135, dtype=np.float32))
    ground = np.clip(46 - 27 * np.hypot(x, y * 0.9), 9, 46)
    table = cv2.resize(cv2.merge([ground * 1.08, ground, ground * 0.96]), (wide, high), interpolation=cv2.INTER_CUBIC)
    return np.uint8(np.clip(picture * cover[..., None] + table * (1 - cover[..., None]), 0, 255))


def print_size(wide: int, high: int) -> tuple[int, int, int, int]:
    """(canvas wide, canvas high, photo wide, photo high) of a photo of this size when it lies as a print."""
    big_w = int(min(3200, max(1920, wide * 1.6)))
    big_h = round(big_w * HEIGHT / WIDTH)
    tall = min(big_h * PRINT_TALL, big_w * 0.86 * high / wide)
    tall = min(tall, max(PRINT_ENLARGE * high * big_w / WIDTH, 0.58 * tall))
    return big_w, big_h, max(2, round(tall * wide / high)), max(2, round(tall))


def print_left(wide: int, high: int, move: dict) -> float:
    """Where a print's left edge is at its nearest, in pixels of the finished picture."""
    big_w, big_h, across, _ = print_size(wide, high)
    nearest = max(0.3, min(float(move['from'][2]), float(move['to'][2])))
    return WIDTH / 2 * (1 - (across + 2 * PRINT_EDGE * big_h) / big_w / nearest)


def print_layers(picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(canvas, cover): the photo with its paper edge on a 16:9 canvas, and how much of the canvas covers what lies behind it
    (0..1): all of it at the photo, a part of it in the shadow round the photo, where the canvas is black."""
    high, wide = picture.shape[:2]
    big_w, big_h, *size = print_size(wide, high)
    fitted = cv2.resize(picture, size, interpolation=cv2.INTER_LANCZOS4 if size[0] > wide else cv2.INTER_AREA)
    left, top = (big_w - size[0]) // 2, round((big_h - size[1]) * 0.36)   # A little high: the subtitles stand under it, not on it.
    shadow = np.zeros((big_h, big_w), np.float32)
    edge = round(big_h * PRINT_EDGE)
    shadow[top - edge + 14:top + size[1] + edge + 14, left - edge + 6:left + size[0] + edge + 6] = 0.8
    cover = cv2.resize(cv2.GaussianBlur(cv2.resize(shadow, (big_w // 4, big_h // 4)), (0, 0), 9), (big_w, big_h))
    canvas = np.zeros((big_h, big_w, 3), np.uint8)
    cover[top - edge:top + size[1] + edge, left - edge:left + size[0] + edge] = 1.0
    canvas[top - edge:top + size[1] + edge, left - edge:left + size[0] + edge] = (206, 214, 218)  # The paper's white edge, a little aged (BGR).
    canvas[top:top + size[1], left:left + size[0]] = fitted
    return canvas, cover


def fit_path(move: dict, wide: float, high: float) -> np.ndarray:
    """Two windows (left, top, across) on a photo, the first and the last: move['from'] and move['to'] are the windows' middles
    and sizes as shares of the photo ([x, y, size]; size 1 is the widest 16:9 window it has). Always inside the photo."""
    full = min(wide, high * WIDTH / HEIGHT)
    rows = []
    for x, y, size in (move['from'], move['to']):
        across = full * min(1.0, max(0.3, float(size)))
        tall = across * HEIGHT / WIDTH
        rows.append((min(max(0.0, x * wide - across / 2), wide - across), min(max(0.0, y * high - tall / 2), high - tall), across))
    return np.asarray(rows, np.float64)
