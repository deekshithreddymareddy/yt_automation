"""Depth on a real still, without inventing anything in it: the sky stands far away, the ground comes nearer row by row.

A photo with one slow zoom reads as a slide. A camera that really moves shifts near things more than far ones, and that
is all this module adds. Two things are needed and both are measured in the photo itself:

    layers = split(picture)               # where the sky ends, or None: the photo is then filmed with a plain move
    scene = Depth(picture, layers)
    frame = scene.view(window, forward=, side=, drift=)      # 1920x1080 BGR

The ground is one plane seen from where the photographer stood: below the horizon its nearness grows evenly with every row
(that is what a flat sea or a field does in any photo), and what stands above the horizon (a tower, a cliff) moves as one
piece, so nothing bends. Behind the skyline only the photo's own sky is carried on, blurred, for the few pixels a move
uncovers. A wrong cut-out looks worse than none, so split() says no whenever the edge is not clean (REASONS).
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

log = logging.getLogger(__name__)

WIDTH, HEIGHT = 1920, 1080
WORK = 480  # The skyline is looked for at this width, then sharpened on the photo itself.
SKY_SHARE = (0.10, 0.72)  # Less sky than this has nothing to move, more leaves no ground.
LEAST_STEP = 9.0  # Levels (Lab) between the two sides of the skyline: under this it is haze, and a cut shows.
CLEAN_SHARE = 0.86  # This much of the skyline must be at least that clear.
FAR = 0.10  # How near the horizon itself is, next to 1.0 at the bottom of the photo.


def _smooth_sky(lab: np.ndarray) -> tuple[np.ndarray, float]:
    """The first row of each column that is not sky any more (Shen and Wang's test: the threshold that makes the two parts
    most alike inside), and how strong that threshold is."""
    grey = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.2)
    steep = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    high, wide = grey.shape
    best, line, used = -1.0, None, 0.0
    flat = lab.reshape(-1, 3)
    for limit in np.geomspace(6, 120, 22):
        over = steep > limit
        first = np.where(over.any(axis=0), over.argmax(axis=0), high)
        sky = np.arange(high)[:, None] < first[None, :]
        share = float(sky.mean())
        if not 0.04 < share < 0.93:
            continue
        above, below = flat[sky.ravel()], flat[~sky.ravel()]
        spread = [np.linalg.eigvalsh(np.cov(part[::7].T)) for part in (above, below)]
        # Alike inside: the sky counts double, as in the paper.
        value = 1.0 / (2.0 * max(1e-3, np.prod(np.maximum(spread[0], 0.05))) ** (1 / 3) + max(1e-3, np.prod(np.maximum(spread[1], 0.05))) ** (1 / 3))
        if value > best:
            best, line, used = value, first, float(limit)
    return line, used


def _guided(guide: np.ndarray, mask: np.ndarray, radius: int, least: float) -> np.ndarray:
    """The mask with its edge laid on the edge in the picture (He's guided filter, grey guide)."""
    size = (2 * radius + 1, 2 * radius + 1)
    mean = lambda array: cv2.blur(array, size)  # noqa: E731
    middle, level = mean(guide), mean(mask)
    slope = (mean(guide * mask) - middle * level) / (mean(guide * guide) - middle * middle + least)
    return mean(slope) * guide + mean(level - slope * middle)


def _filled(mask: np.ndarray) -> np.ndarray:
    """The mask with its holes closed (a white tower between its own dark edges)."""
    _, names = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
    rim = set(np.unique(np.concatenate([names[0], names[-1], names[:, 0], names[:, -1]]))) - {0}
    return mask | ~np.isin(names, list(rim)) & (names > 0)


def _standing(lab: np.ndarray, ground: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(sky, ground, odd): what stands on the skyline and was taken for sky (a pale lighthouse in haze) goes to the ground,
    or it would slide off its own island. odd is the share of the sky that is neither (birds, far islands, a horizon)."""
    sky, (high, wide) = ~ground, ground.shape
    fine = np.linalg.norm(lab - cv2.GaussianBlur(lab, (0, 0), 6), axis=2)
    edge = np.hypot(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1)) / 4
    # The skyline's own rim is left out: along it everything would hang together as one wide piece.
    inside = cv2.erode(sky.astype(np.uint8), np.ones((7, 7), np.uint8), borderValue=1) > 0
    if inside.sum() < 100:
        return sky, ground, 1.0
    sharp = np.minimum(fine / 2, edge)
    limit = max(2.2, 1.6 * float(np.percentile(sharp[inside], 92)))  # A sky full of clouds has edges of its own.
    apart = cv2.morphologyEx((inside & (sharp > limit)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    count, names, boxes, _ = cv2.connectedComponentsWithStats(apart.astype(np.uint8), connectivity=8)
    first = np.where(ground.any(axis=0), ground.argmax(axis=0), high)
    grown = ground.copy()
    for number in range(1, count):
        left, top, across, tall, area = boxes[number]
        # Standing: narrow, taller than a streak of cloud, and with the ground close under it.
        if tall < 8 or area < 24 or across > wide * 0.24 or tall < across * 0.35:
            continue
        if float(np.percentile(fine[names == number], 85)) < 9.0:
            continue  # The soft edge of a cloud, not of a wall.
        columns = np.arange(left, left + across)
        if np.median(first[columns]) - (top + tall) > high * 0.13:
            continue
        for column in columns:
            here = np.flatnonzero(names[:, column] == number)
            if here.size:
                grown[max(0, here[0] - 1):first[column], column] = True
    grown = _filled(grown)
    # Only what still hangs together, so no speck is left in the air.
    _, names = cv2.connectedComponents(cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)))
    grown &= np.isin(names, list(set(np.unique(names[-1])) - {0}))
    rest = apart & ~grown
    return ~grown, grown, float(rest.sum() / max(1, (~grown).sum()))


def split(picture: np.ndarray) -> dict | None:
    """{'land': the ground's opacity 0..255 (uint8, the photo's size), 'horizon': 0..1, 'clean': 0..1, 'open': whether the
    sky is only sky and may drift}, or None when the photo
    has no sky with a clean edge. Birds in the sky belong to the sky."""
    layers, why = look(picture)
    if layers is None:
        log.debug('No depth: %s', why)
    return layers


def look(picture: np.ndarray) -> tuple[dict | None, str]:
    """split's answer, and in one line why it said no."""
    high, wide = picture.shape[:2]
    if wide < 600 or high < 400:
        return None, 'the photo is too small'
    size = (WORK, max(2, round(WORK * high / wide)))
    small = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    line, limit = _smooth_sky(lab)
    if line is None:
        return None, 'no even part along the top'
    rows = np.arange(size[1])[:, None]
    sky = rows < line[None, :]
    if (line < 3).mean() > 0.55:
        return None, 'the top of the photo is not sky'
    # Refined with the colours of both parts: a bird or a bright cloud stops the first test, not this one.
    reach = max(6, size[1] // 14)
    mark = np.full(sky.shape, cv2.GC_PR_FGD, np.uint8)
    mark[sky] = cv2.GC_PR_BGD
    mark[rows[:, 0] < 2] = np.where(line >= 3, cv2.GC_BGD, cv2.GC_PR_FGD)
    mark[cv2.erode(sky.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0] = cv2.GC_BGD
    mark[-max(4, size[1] // 9):] = cv2.GC_FGD
    try:
        cv2.setRNGSeed(1)
        cv2.grabCut(small, mark, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None, 'the two parts could not be told apart'
    refined = (mark == cv2.GC_BGD) | (mark == cv2.GC_PR_BGD)
    # Only what hangs together: the sky from the top edge, the ground from the bottom edge.
    _, names = cv2.connectedComponents(refined.astype(np.uint8))
    top = set(np.unique(names[0])) - {0}
    refined = np.isin(names, list(top)) & refined
    _, names = cv2.connectedComponents((~refined).astype(np.uint8), connectivity=4)
    bottom = set(np.unique(names[-1])) - {0}
    ground = np.isin(names, list(bottom)) & ~refined
    before = np.where(ground.any(axis=0), ground.argmax(axis=0), size[1])
    refined, ground, odd = _standing(lab, ground)
    share = float(refined.mean())
    if not SKY_SHARE[0] <= share <= SKY_SHARE[1]:
        return None, f'{share:.0%} of it is sky'
    lowest = np.where(ground.any(axis=0), ground.argmax(axis=0), size[1])  # The skyline's row in each column.
    under = np.array([(~ground[row:, column]).mean() if row < size[1] else 1.0 for column, row in enumerate(lowest)])
    if float((under > 0.12).mean()) > 0.10:
        return None, 'sky shows under the ground'
    # How clear the edge is: the photo a little above it against a little below it, in every column where there is sky.
    step, seen = [], [column for column, row in enumerate(lowest) if 6 <= row < size[1] - 8]
    if len(seen) < size[0] * 0.4:
        return None, 'too little of the skyline is in the photo'
    soft = cv2.GaussianBlur(lab, (0, 0), 1.0)
    for column in seen:
        row = lowest[column]
        if row != before[column]:
            continue  # Something that stands there: its sides are clear, its empty corners need not be.
        step.append(float(np.linalg.norm(soft[row - 4, column] - soft[min(size[1] - 1, row + 4), column])))
    clean = float((np.asarray(step) >= LEAST_STEP).mean())
    if clean < CLEAN_SHARE:
        return None, f'only {clean:.0%} of the skyline is clear'
    first = rows < line[None, :]
    agree = float((first & refined).sum() / max(1, (first | refined).sum()))
    if agree < 0.62:
        return None, 'the two ways of finding the sky do not agree'
    jumps = np.abs(np.diff(lowest[seen].astype(float)))
    if float((jumps > size[1] * 0.05).mean()) > 0.05:
        return None, 'the skyline is ragged'
    if float(np.abs(cv2.Laplacian(lab[..., 0], cv2.CV_32F))[cv2.erode(refined.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0].mean() or 0) > 6.0:
        return None, 'the sky is not even'
    # The horizon is where the ground is farthest: near the lowest rows the skyline reaches.
    horizon = float(np.percentile(lowest[seen], 88)) / size[1]
    if horizon > 0.86:
        return None, 'there is almost no ground under the horizon'
    # The edge on the photo itself: soft by a pixel or two, and pulled a little into the ground so that no bright rim of
    # sky travels with it.
    mask = cv2.resize(ground.astype(np.float32), (wide, high), interpolation=cv2.INTER_LINEAR)
    guide = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    fine = _guided(guide, mask, max(3, round(wide / WORK * 1.5)), 1e-4)
    near = cv2.GaussianBlur(mask, (0, 0), wide / WORK * 1.5)
    fine = np.where(near > 0.985, 1.0, np.where(near < 0.015, 0.0, fine))
    alpha = np.clip((fine - 0.40) / 0.45, 0, 1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)
    # The sky may drift by itself only when it is nothing but sky: no far island, no line of sea in it.
    level = np.array([lab[row, refined[row], 0].mean() if refined[row].sum() > 40 else np.nan for row in range(size[1])])
    level = level[~np.isnan(level)]
    line_in_it = float(np.abs(level[4:] - level[:-4]).max()) if len(level) > 8 else 0.0
    return {'land': np.uint8(np.round(alpha * 255)), 'horizon': horizon, 'clean': round(clean, 3),
            'open': bool(odd < 0.02 and line_in_it < 5.0)}, ''


def carried_on(picture: np.ndarray, land: np.ndarray) -> np.ndarray:
    """The photo's sky carried on behind the ground: its own colours nearest to the skyline, more and more blurred. Only the
    first few pixels are ever seen."""
    high, wide = picture.shape[:2]
    small = cv2.resize(picture, (wide // 4, high // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    # A little clear of the edge: the ground's own dark rim must not be smeared into the sky.
    # A saved photo has a faint ring around every hard edge: it would stay behind as a ghost when a tower moves on.
    clear = max(5, round(wide / 260)) | 1
    open_sky = cv2.erode(cv2.resize(255 - land, (wide // 4, high // 4), interpolation=cv2.INTER_AREA), np.ones((clear, clear), np.uint8))
    weight = (open_sky > 250).astype(np.float32)
    out, filled = small * weight[..., None], weight.copy()
    for sigma in (3, 8, 20, 50, 120):  # Pull the known sky outwards, the near before the far.
        spread = cv2.GaussianBlur(weight, (0, 0), sigma)
        colour = cv2.GaussianBlur(small * weight[..., None], (0, 0), sigma) / np.maximum(spread, 1e-6)[..., None]
        take = np.clip((spread - 0.01) / 0.05, 0, 1) * (1 - filled)
        out += colour * take[..., None]
        filled += take
    rest = np.clip(1 - filled, 0, 1)
    out += np.average(small.reshape(-1, 3), axis=0, weights=weight.ravel() + 1e-6) * rest[..., None]
    behind = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (wide, high), interpolation=cv2.INTER_CUBIC)
    ring = max(9, round(wide / 64)) | 1
    keep = cv2.GaussianBlur(cv2.erode(255 - land, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring, ring))), (0, 0), ring / 5).astype(np.float32)[..., None] / 255
    return np.uint8(np.clip(picture * keep + behind * (1 - keep), 0, 255))


class Depth:
    """One split photo, filmed. All positions are in the photo's own pixels."""

    def __init__(self, picture: np.ndarray, layers: dict):
        self.high, self.wide = picture.shape[:2]
        alpha = layers['land']
        self.horizon = float(layers['horizon']) * self.high
        self.sky = carried_on(picture, alpha)
        self.land = cv2.merge([*cv2.split(picture), alpha])
        rows = np.flatnonzero(alpha.min(axis=1) < 250)
        self.solid = int(rows[-1]) + 2 if rows.size else 0  # From this row down there is only ground.
        self.map_y = np.empty((HEIGHT, WIDTH), np.float32)

    def near(self, row: np.ndarray) -> np.ndarray:
        """How near a row of the ground is: FAR at and above the horizon, 1 at the photo's bottom, one even plane."""
        along = (row - self.horizon) / max(1.0, self.high - self.horizon)
        soft = 0.04  # The plane's start is a curve, not a corner.
        along = np.where(along < -soft, 0.0, np.where(along > soft, along, (along + soft) ** 2 / (4 * soft)))
        return FAR + (1 - FAR) * np.minimum(1.2, along)

    def view(self, window, *, forward: float = 0.0, side: float = 0.0, drift: float = 0.0, aim: float = 0.5) -> np.ndarray:
        """The window (left, top, wide) of the photo on the screen, after the camera has gone forward (0.06: the nearest
        ground is 6% larger) and sideways (side: the nearest ground has moved that many photo pixels to the left; the far
        parts less). drift: the sky's own pixels to the right. aim: which column (0..1) the camera goes toward."""
        left, top, across = (float(value) for value in window)
        scale = across / WIDTH
        x, y = left + (self._pixels(WIDTH) + 0.5) * scale - 0.5, top + (self._pixels(HEIGHT) + 0.5) * scale - 0.5
        centre_x, centre_y = aim * self.wide, self.horizon
        # Which row of the photo each row of the screen shows: it depends on its nearness, which depends on the row. The
        # answer is found in a few rounds (the moves are a few percent).
        row = y.astype(np.float64)
        for _ in range(6):
            row = centre_y + (y - centre_y) / (1 + forward * self.near(row))
        near = self.near(row)
        grow = 1 + forward * near
        map_y = self.map_y
        np.copyto(map_y, row.astype(np.float32)[:, None])
        # x is a straight line in every row, so the whole map is one small matrix product.
        ends = np.stack([1 / grow, centre_x - centre_x / grow + side * near], axis=1).astype(np.float32)
        map_x = cv2.gemm(ends, np.stack([x, np.ones(WIDTH, np.float32)]).astype(np.float32), 1, None, 0)
        land = cv2.remap(self.land, map_x, map_y, cv2.INTER_LINEAR if scale < 1.3 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        colour = cv2.cvtColor(land, cv2.COLOR_BGRA2BGR)
        last = int(np.searchsorted(row, self.solid))  # Only the rows with some sky in them have to be mixed.
        if last <= 0:
            return colour
        still = 1 + forward * FAR * 0.35  # The sky is farther than the horizon's hills.
        matrix = np.float64([[scale / still, 0, centre_x + (left - centre_x) / still - drift + side * FAR * 0.35],
                             [0, scale / still, centre_y + (top - centre_y) / still]])
        sky = cv2.warpAffine(self.sky, matrix, (WIDTH, last), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        near_share = cv2.extractChannel(land[:last], 3).astype(np.float32) * np.float32(1 / 255)
        colour[:last] = cv2.blendLinear(colour[:last], sky, near_share, 1 - near_share)
        return colour

    @staticmethod
    def _pixels(count: int) -> np.ndarray:
        return np.arange(count, dtype=np.float32)
