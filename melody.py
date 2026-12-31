"""melody.py: the ups and downs of a voice inside a sentence, measured and, when they are too small, made as large as a person's.

Measured on 29 Dec 2026 over readings by volunteers (LibriVox): a man telling a story moves 7.6 to 11.1 semitones inside seven seconds.
The story voice moved 4.9 to 5.6: every word right, and still the flat line a listener hears as a machine. `livelier` keeps the melody
the voice already has and makes it larger; the words, the timing and the sound of the voice (its formants) stay as they are, because each
period of the voice is moved, not stretched (TD-PSOLA). numpy only.
"""
from __future__ import annotations

import numpy as np

HUMAN = 7.8          # Semitones (10th to 90th percentile) inside a stretch of speech that a calm teller reaches.
MOST = 1.55          # A melody is never made larger than this times itself: beyond it, it sings.
UP, DOWN = 2.6, 1.7  # Semitones one moment may be moved at most. Low is short: a voice that is pushed down creaks.
LOW, HIGH = 60.0, 400.0
CREAK = 68.0         # Hz. Below it the voice is creaking: its periods are not regular and are left alone.


def track(sound: np.ndarray, rate: int, hop: float = 0.01, win: float = 0.045) -> tuple[np.ndarray, np.ndarray]:
    """(times, Hz or 0 where there is no voice): normalised cross-correlation at about 8 kHz and the best path through it."""
    if len(sound) < rate * (win + 1 / LOW + 3 * hop):
        return np.zeros(0), np.zeros(0)
    step = max(1, int(round(rate / 8000)))
    kernel = np.hanning(2 * step + 1)
    x = np.convolve(sound.astype(np.float64), kernel / kernel.sum(), 'same')[::step]
    q = rate / step
    jump_by, width = int(q * hop), int(q * win)
    lags = np.arange(int(q / HIGH), int(q / LOW) + 1)
    count = (len(x) - width - lags[-1]) // jump_by
    if count < 3:
        return np.zeros(0), np.zeros(0)
    at = np.arange(count) * jump_by
    squares = np.concatenate([[0.0], np.cumsum(x ** 2)])
    here = squares[at + width] - squares[at]
    alike = np.empty((count, len(lags)), np.float32)
    for column, lag in enumerate(lags):
        run = np.concatenate([[0.0], np.cumsum(x[:-lag] * x[lag:])])
        alike[:, column] = (run[at + width] - run[at]) / np.sqrt(here * (squares[at + width + lag] - squares[at + lag]) + 1e-6)
    steps = 12 * np.log2(lags.astype(float))
    leap = np.minimum(0.055 * np.abs(steps[:, None] - steps[None, :]), 0.9).astype(np.float32)
    rows = np.arange(count)

    def way(score: np.ndarray) -> np.ndarray:
        best, back = score[0].copy(), np.zeros((count, len(lags)), np.int16)
        for row in range(1, count):
            ways = best[:, None] - leap
            back[row] = ways.argmax(0)
            best = ways.max(0) + score[row]
        path, spot = np.empty(count, int), int(best.argmax())
        for row in range(count - 1, -1, -1):
            path[row] = spot
            spot = back[row][spot]
        return path

    # Twice: an open vowel looks almost the same after half a period and after two. The second time it is known how high this voice is,
    # and an octave away from there has to be much clearer to be believed.
    path = way(alike - 0.0004 * lags * 8000 / q)
    sure = alike[rows, path] > 0.75
    if sure.sum() > 30:
        middle = np.median(steps[path[sure]])
        path = way(alike - 0.0002 * lags * 8000 / q - 0.035 * np.maximum(np.abs(steps - middle) - 5.0, 0))
    peak, left, right = alike[rows, path], alike[rows, np.maximum(path - 1, 0)], alike[rows, np.minimum(path + 1, len(lags) - 1)]
    bend = left - 2 * peak + right
    safe = np.where(np.abs(bend) > 1e-6, bend, 1.0)
    off = np.where(np.abs(bend) > 1e-6, np.clip(0.5 * (left - right) / safe, -0.5, 0.5), 0.0)
    voiced = (peak > 0.6) & (np.sqrt(here / width) > 0.008)
    return at / q + win / 2, np.where(voiced, q / (lags[path] + off), 0.0)


def reach(hertz: np.ndarray) -> float:
    """Semitones between the low and the high tenth of the melody; 0 when there is too little voice to say."""
    hertz = hertz[hertz > 0]
    if len(hertz) < 60:
        return 0.0
    steps = 12 * np.log2(hertz / np.median(hertz))
    steps = steps[np.abs(steps) < 12]
    return float(np.percentile(steps, 90) - np.percentile(steps, 10))


def _even(values: np.ndarray, width: int) -> np.ndarray:
    kernel = np.hanning(width + 2)[1:-1]
    padded = np.pad(values, (width // 2, width - 1 - width // 2), 'edge')
    return np.convolve(padded, kernel / kernel.sum(), 'valid')


def moves(times: np.ndarray, hertz: np.ndarray, factor: float, lift: float = 0.0) -> np.ndarray:
    """How many semitones each moment is moved: its own distance from the middle of the line, (factor - 1) times, and `lift` for all."""
    good = hertz > CREAK
    if good.sum() < 20:
        return np.zeros(len(hertz))
    middle = np.median(hertz[good])
    steps = np.interp(times, times[good], 12 * np.log2(hertz[good] / middle))
    steps = _even(np.clip(steps, -9, 12), 9)   # The melody, not the tremble of single periods.
    return np.clip((factor - 1) * steps, -DOWN, UP) + lift


def _marks(sound: np.ndarray, rate: int, times: np.ndarray, hertz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(samples, period there; 0 = no voice): one mark for each period of the voice, every 5 ms where there is none."""
    plain, length = int(rate * 0.005), len(sound)
    grid = np.arange(0, length, plain)
    at_grid = np.zeros(len(grid)) if not len(times) else hertz[np.clip(np.searchsorted(times, grid / rate), 0, len(hertz) - 1)]
    places, periods, at, last = [], [], 0, 0
    kernel = np.hanning(int(rate / 900) | 1)
    soft = np.convolve(sound, kernel / kernel.sum(), 'same')
    sign = 1.0 if abs(float((soft ** 3).mean())) < 1e-12 or float((soft ** 3).mean()) > 0 else -1.0
    while at < length:
        pitch = at_grid[min(at // plain, len(grid) - 1)]
        if pitch <= 0:
            places.append(at)
            periods.append(0)
            at, last = at + plain, 0
            continue
        period = rate / pitch
        if not last:   # The voice sets in: on the highest peak of its first period.
            part = soft[at:at + int(period)] * sign
            spot = at + int(part.argmax()) if len(part) else at
        else:          # The next period: where it looks most like the one before.
            half, slack = int(period * 0.5), max(2, int(period * 0.18))
            near = last + int(round(period))
            old = sound[max(0, last - half):last + half]
            spot = near
            if last - half >= 0 and near + slack + half < length and len(old) == 2 * half:
                field = sound[near - slack - half:near + slack + half]
                match = np.correlate(field, old, 'valid')
                energy = np.sqrt(np.convolve(field ** 2, np.ones(2 * half), 'valid')) + 1e-6
                spot = near - slack + int((match / energy - 0.02 * np.abs(np.arange(len(match)) - slack) / slack * np.sqrt((old ** 2).sum())).argmax())
        if spot >= length:
            break
        if places and spot <= places[-1]:
            spot = places[-1] + max(1, int(period * 0.8))
            if spot >= length:
                break
        places.append(spot)
        periods.append(int(round(period)))
        last, at = spot, spot + int(period * 0.75)
        if at_grid[min((spot + int(period)) // plain, len(grid) - 1)] <= 0:
            at, last = spot + min(plain, int(period)), 0
    places, periods = np.array(places, int), np.array(periods, int)
    # Every stretch of voice: its marks onto the loud part of the period (where the vocal folds close). Between two of them the
    # periods would be cut through their middle, and moving them would take away some of the sound.
    power = np.convolve(sound ** 2, np.hanning(int(rate * 0.0025) | 1), 'same')
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (periods > 0).astype(int), [0]])))
    for first, last in zip(edges[::2], edges[1::2]):
        def strength(part: float) -> float:
            return float(power[np.clip(places[first:last] + (part * periods[first:last]).astype(int), 0, length - 1)].sum())
        part = max(np.linspace(-0.5, 0.5, 21), key=lambda one: (strength(one), -abs(one)))
        places[first:last] = np.clip(places[first:last] + (part * periods[first:last]).astype(int), 0, length - 1)
    keep = np.concatenate([[True], np.diff(np.maximum.accumulate(places)) > 0]) if len(places) else np.zeros(0, bool)
    return places[keep], periods[keep]


def moved(sound: np.ndarray, rate: int, times: np.ndarray, hertz: np.ndarray, semitones: np.ndarray) -> np.ndarray:
    """The same words at the same moments, each period of the voice put closer to the next or further from it."""
    sound = np.asarray(sound, np.float64)
    if not len(times):
        return sound.astype(np.float32)
    places, periods = _marks(sound, rate, times, hertz)
    if len(places) < 8 or not (periods > 0).any():
        return sound.astype(np.float32)
    out, weight = np.zeros(len(sound) + rate), np.zeros(len(sound) + rate)
    ratio = 2 ** (np.interp(places / rate, times, semitones) / 12)
    plain, index, now = int(rate * 0.005), 0, float(places[0])
    while True:
        place, period = places[index], periods[index]
        half = period or plain
        first, last = max(0, place - half), min(len(sound), place + half)
        window = 0.5 + 0.5 * np.cos(np.pi * (np.arange(first, last) - place) / half)
        start = int(round(now)) - (place - first)
        cut = max(0, -start)
        out[start + cut:start + last - first] += (sound[first:last] * window)[cut:]
        weight[start + cut:start + last - first] += window[cut:]
        if not period:       # No voice: as it is, and in step with the recording again.
            index += 1
            if index >= len(places):
                break
            now = float(places[index])
            continue
        gap = places[index + 1] - place if index + 1 < len(places) else period
        now += gap / ratio[index]
        while index + 1 < len(places) and periods[index] and abs(places[index + 1] - now) <= abs(places[index] - now):
            index += 1       # The period of the recording that lies nearest to this moment.
        if index + 1 >= len(places) and now - places[index] >= half / 2:
            break
        if not periods[index]:
            now = float(places[index])
    out, weight = out[:len(sound)], weight[:len(sound)]
    done = out / np.maximum(weight, 0.35)
    before, after = float(np.sqrt((sound ** 2).mean())), float(np.sqrt((done ** 2).mean()))
    return (done * (before / after if after > 1e-9 else 1.0)).astype(np.float32)


def livelier(sound: np.ndarray, rate: int, want: float = HUMAN, lift: float = 0.0, known: float = 0.0) -> tuple[np.ndarray, dict]:
    """(the same recording with a melody as large as a person's, what was done). `known` is the reach of the whole chapter when a single
    line is too short to judge by itself; `lift` moves the whole line by so many semitones."""
    times, hertz = track(np.asarray(sound, np.float32), rate)
    own = reach(hertz)
    has = own if own and not known else (own + known) / 2 if own else known
    factor = float(np.clip(want / has, 1.0, MOST)) if has else 1.0
    if factor < 1.03 and abs(lift) < 0.03:
        return np.asarray(sound, np.float32), {'reach': round(own, 2), 'factor': 1.0}
    return moved(sound, rate, times, hertz, moves(times, hertz, factor, lift)), {'reach': round(own, 2), 'factor': round(factor, 3)}
