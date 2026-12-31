"""Royalty-free sounds made on this computer: sound effects and background music.

Everything here is synthesized from sine waves and noise with numpy, so the files
are yours to use anywhere, with no licence or credit needed. They are written
once to assets/generated/ and reused. For clips, your own files in assets/music
and assets/sfx always come first.

Fear videos (true crime, ghosts, legends) get their own beds (dread, suspense,
eerie: no drums, no tunes, three seeded variants each) and effects (boom, swell,
heartbeat, static, roomtone, wind). Your own files in assets/music/<mood>/ and
assets/sfx/<effect>/ are listed ahead of them; see assets/README-licences.txt.

    python sounds.py            # make any missing files
    python sounds.py --force    # make them all again
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import wave
import zlib

import numpy as np

from local_runtime import ROOT, executable
from voice import write_wav

RATE = 48000
GENERATED = ROOT / 'assets' / 'generated'
FEAR_MOODS = ('dread', 'suspense', 'eerie')
MOODS = ('upbeat', 'chill', 'dramatic', 'inspiring', 'mysterious', *FEAR_MOODS)
VARIANTS = 3  # Seeded versions of each fear bed, so uploads don't all share one bed.
USER_ASSETS = ROOT / 'assets'
AUDIO_TYPES = ('.wav', '.mp3', '.m4a', '.aac', '.ogg', '.flac')
README = '''These sounds were synthesized by Local Shorts (sounds.py) from sine waves and noise.
They are not copied from anywhere, so you may use them in any video, including monetized ones.
Delete this folder to make them again. Your own files in assets/music and assets/sfx are used first for clips.
'''
# Chords as MIDI notes: the bass note first, then the pad notes. One chord per bar.
MUSIC = {
    'chill': {'bpm': 78, 'drums': 'soft', 'chords': ((36, 52, 55, 59), (45, 52, 55, 60), (41, 52, 57, 60), (43, 50, 55, 59))},
    'upbeat': {'bpm': 112, 'drums': 'pop', 'chords': ((36, 52, 55, 60), (43, 50, 55, 59), (45, 52, 57, 60), (41, 53, 57, 60))},
    'inspiring': {'bpm': 92, 'drums': 'soft', 'chords': ((41, 53, 57, 60), (36, 52, 55, 60), (43, 50, 55, 59), (45, 52, 57, 60))},
    'dramatic': {'bpm': 84, 'drums': 'pulse', 'chords': ((45, 52, 57, 60), (41, 53, 57, 60), (36, 52, 55, 60), (40, 52, 56, 59))},
    'mysterious': {'bpm': 70, 'drums': None, 'chords': ((38, 50, 53, 57), (46, 50, 53, 58), (43, 50, 55, 58), (45, 49, 52, 57))},
}
# Fear beds have no chords or beat; 60 bpm only sets the bar, so the usual 16 bars make a 64 s loop.
# 'rms' is the level that puts each one at the same -18.2 LUFS as the beds above (longedit.BED_LOUDNESS).
MUSIC.update({
    'dread': {'bpm': 60, 'drums': None, 'rms': -18.85},
    'suspense': {'bpm': 60, 'drums': None, 'rms': -18.8},
    'eerie': {'bpm': 60, 'drums': None, 'rms': -20.1},
})
LICENCES = '''Sounds you add yourself (fear videos)

Put music for a fear mood in assets/music/dread/, assets/music/suspense/ or assets/music/eerie/,
and effects in assets/sfx/boom/, swell/, heartbeat/, static/, roomtone/ or wind/.
Your files are listed ahead of the ones this app makes, and a video uses your music when the mood has any.

Allowed:
- YouTube Audio Library tracks marked "Attribution not required" (https://support.google.com/youtube/answer/3376882).
- Freesound sounds under CC0 (Creative Commons 0).
- Pixabay music and effects. Keep the licence certificate: some Pixabay tracks are registered with Content ID.

Not allowed:
- BBC Sound Effects: personal and educational use only
  (https://cdm.link/bbc-gives-away-16k-wav-sound-effects-disallows-using/).
- Anything under CC BY-NC (no commercial use), since monetized videos are commercial.

Sonniss GDC bundle sounds may be used in videos but never as AI training data
(https://sonniss.com/gdc-bundle-license/).

Keep a row in assets/licences.csv for every file you add: url, licence, author, date.
The sounds in assets/generated/ were synthesized by this app and need no licence or credit.
'''
_lock = threading.Lock()


def times(seconds: float) -> np.ndarray:
    return np.arange(int(round(seconds * RATE))) / RATE


def normalize(audio: np.ndarray, peak: float = 0.9) -> np.ndarray:
    return audio * (peak / max(float(np.max(np.abs(audio))), 1e-9))


def stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Equal-power pan from -1 (left) to 1 (right)."""
    return np.stack([mono * np.sqrt((1 - pan) / 2), mono * np.sqrt((1 + pan) / 2)], axis=1) * np.sqrt(2)


def midi(note: int) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def whoosh(duration: float = 0.5, seed: int = 7, rise: float = 0.6) -> np.ndarray:
    """Noise whose band sweeps up then down, panned across: a transition swish."""
    rng = np.random.default_rng(seed)
    count, frame, hop = int(duration * RATE), 2048, 256
    noise = rng.standard_normal(count + frame)
    window, frequencies = np.hanning(frame), np.fft.rfftfreq(frame, 1 / RATE)
    out = np.zeros(count + frame)
    for start in range(0, count, hop):
        position = start / count
        center = (300 * (3500 / 300) ** (position / rise) if position < rise
                  else 3500 * (700 / 3500) ** ((position - rise) / (1 - rise)))
        gain = np.exp(-0.5 * (np.log2(np.maximum(frequencies, 20) / center) / 0.9) ** 2)
        out[start:start + frame] += np.fft.irfft(np.fft.rfft(noise[start:start + frame] * window) * gain, frame) * window
    position = np.arange(count) / count
    shape = np.where(position < rise, (position / rise) ** 2, ((1 - position) / (1 - rise)) ** 1.5)
    mono = normalize(out[:count] * shape)
    pan = np.linspace(-0.6, 0.6, count)
    return normalize(np.stack([mono * np.sqrt((1 - pan) / 2), mono * np.sqrt((1 + pan) / 2)], axis=1))


def riser(duration: float = 1.8, seed: int = 13) -> np.ndarray:
    """A build-up into a hit: noise sweeping up with a rising tone, loudest at the very end."""
    swell = whoosh(duration, seed, rise=0.96)
    t = np.arange(len(swell)) / RATE
    frequency = 180 * 4.0 ** (t / duration)
    tone = np.sin(2 * np.pi * np.cumsum(frequency) / RATE) * (t / duration) ** 3 * 0.35
    out = swell + stereo(tone)
    out[-round(0.015 * RATE):] *= np.linspace(1, 0, round(0.015 * RATE))[:, None]  # No click at the cut.
    return normalize(out)


def pop(duration: float = 0.12) -> np.ndarray:
    t = times(duration)
    frequency = 260 + 900 * np.exp(-t * 45)
    tone = np.sin(2 * np.pi * np.cumsum(frequency) / RATE) * np.exp(-t * 40)
    click = np.random.default_rng(3).standard_normal(len(t)) * np.exp(-t * 900) * 0.25
    return normalize(stereo(tone + click))


def ding(duration: float = 1.0, base: float = 1318.5) -> np.ndarray:
    t = times(duration)
    partials = ((1.0, 1.0, 3.2), (2.0, 0.35, 5.0), (2.76, 0.22, 7.0), (5.4, 0.08, 11.0))
    tone = sum(level * np.sin(2 * np.pi * base * ratio * t) * np.exp(-t * decay) for ratio, level, decay in partials)
    return normalize(stereo(tone * np.minimum(1.0, t / 0.004)))


def impact(duration: float = 0.9, seed: int = 5) -> np.ndarray:
    t = times(duration)
    frequency = 42 + 110 * np.exp(-t * 16)
    boom = np.sin(2 * np.pi * np.cumsum(frequency) / RATE) * np.exp(-t * 4.5)
    noise = np.convolve(np.random.default_rng(seed).standard_normal(len(t)), np.ones(24) / 24, mode='same')
    thud = noise * np.exp(-t * 28) * 2.5
    return normalize(stereo(np.tanh(1.6 * normalize(boom + thud))))


@lru_cache(maxsize=256)
def pad_note(note: int, length: float) -> np.ndarray:
    """A soft, slightly detuned stereo pad: slow attack, long release."""
    release = 0.7
    t = times(length + release)
    shape = np.minimum(1.0, t / 0.45) * np.where(t < length, 1.0, np.exp(-(t - length) / (release / 4)))
    shape *= 1 + 0.08 * np.sin(2 * np.pi * 0.3 * t)
    frequency = midi(note)

    def voice(detune: float) -> np.ndarray:
        f = frequency * (1 + detune)
        return (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6 * np.pi * f * t))

    return np.stack([voice(-0.0012) * shape, voice(0.0012) * shape], axis=1)


@lru_cache(maxsize=256)
def pluck(note: int, length: float, decay: float) -> np.ndarray:
    t = times(length)
    frequency = midi(note)
    tone = (np.sin(2 * np.pi * frequency * t) + 0.45 * np.sin(4 * np.pi * frequency * t)
            + 0.15 * np.sin(6 * np.pi * frequency * t))
    return tone * np.exp(-t * decay) * np.minimum(1.0, t / 0.003)


@lru_cache(maxsize=8)
def drum(kind: str) -> np.ndarray:
    rng = np.random.default_rng({'kick': 1, 'hat': 2, 'clap': 4, 'tom': 6}[kind])
    if kind in ('kick', 'tom'):
        t = times(0.4 if kind == 'kick' else 0.6)
        low, drop, decay = (45, 90, 9) if kind == 'kick' else (70, 60, 6)
        frequency = low + drop * np.exp(-t * 30)
        return np.sin(2 * np.pi * np.cumsum(frequency) / RATE) * np.exp(-t * decay)
    if kind == 'hat':
        t = times(0.06)
        return np.diff(rng.standard_normal(len(t) + 1)) * np.exp(-t * 70) * 0.5
    t = times(0.2)
    noise = np.diff(rng.standard_normal(len(t) + 1)) * np.exp(-t * 22)
    return noise * 0.6 + np.sin(2 * np.pi * 185 * t) * np.exp(-t * 20) * 0.3


def music(mood: str, bars: int = 16) -> np.ndarray:
    """A loopable background bed: pad chords, bass, a plucked arpeggio and light drums.
    A family mood (FAMILY_MUSIC) may leave out the bass or the arpeggio, play it in sixteenths, add a soft
    piano, or use another drum style; TEXTURES are made without chords at all."""
    if mood in FEAR_MOODS:  # No chords or drums: the first seeded variant of a fear bed.
        return fear_bed(mood, 1, bars * 4 * 60 / MUSIC[mood]['bpm'])
    if mood in TEXTURES:
        return TEXTURES[mood](bars * 4 * 60 / TEXTURE_BPM, np.random.default_rng(zlib.crc32(mood.encode())))
    spec = MUSIC[mood] if mood in MUSIC else FAMILY_MUSIC[mood]
    beat = 60 / spec['bpm']
    bar = 4 * beat
    total, tail = int(round(bars * bar * RATE)), int(2.0 * RATE)
    dry, wet = np.zeros((total + tail, 2)), np.zeros((total + tail, 2))

    def add(bus: np.ndarray, sound: np.ndarray, at: float, gain: float, pan: float = 0.0) -> None:
        sound = stereo(sound, pan) if sound.ndim == 1 else sound
        start = int(round(at * RATE))
        stop = min(start + len(sound), len(bus))
        bus[start:stop] += sound[:stop - start] * gain

    for index in range(bars):
        bass, *notes = spec['chords'][index % len(spec['chords'])]
        start = index * bar
        for note in notes:
            add(wet, pad_note(note, round(bar, 4)), start, spec.get('pad', 0.11))
        hits = range(4) if spec['drums'] == 'pop' else (0, 2)
        if spec.get('bass', True):
            for beat_index in hits:
                add(dry, pluck(bass, round(beat * 1.8, 4), 3.5), start + beat_index * beat, 0.30)
        if spec.get('arp', mood != 'dramatic'):
            pattern = [notes[0], notes[1], notes[2], notes[1]] if len(notes) > 2 else notes
            steps = spec.get('arp_steps', 8)
            for step in range(steps):
                add(wet, pluck(pattern[step % len(pattern)] + spec.get('arp_octave', 12), 0.5, spec.get('arp_decay', 8.0)),
                    start + step * beat / (steps // 4), spec.get('arp_gain', 0.07), pan=-0.4 if step % 2 else 0.4)
        if spec.get('piano'):  # A soft piano: the chord broken upwards, one note a beat, ringing on.
            for step, note in enumerate((notes + notes)[:4]):
                add(wet, piano(note + 12, round(beat * 2.5, 4)), start + step * beat, 0.16, pan=(step - 1.5) * 0.2)
        style = spec['drums']
        if style == 'soft':
            for at in (0, 2.5):
                add(dry, drum('kick'), start + at * beat, 0.35)
            for step in range(8):
                add(dry, drum('hat'), start + step * beat / 2, 0.05 if step % 2 else 0.03, pan=0.3)
        elif style == 'pop':
            for at in range(4):
                add(dry, drum('kick'), start + at * beat, 0.4)
            for at in (1, 3):
                add(dry, drum('clap'), start + at * beat, 0.16)
            for step in range(8):
                add(dry, drum('hat'), start + step * beat / 2, 0.06 if step % 2 else 0.035, pan=0.3)
        elif style == 'pulse':
            for at in range(4):
                add(dry, drum('tom'), start + at * beat, 0.25 if at else 0.35)
        elif style == 'epic':  # Low, wide drums: a kick on one and the and-of-three, toms around them.
            for at, gain in ((0, 0.42), (2.5, 0.3)):
                add(dry, drum('kick'), start + at * beat, gain)
            for at, gain in ((1, 0.2), (3, 0.24), (3.5, 0.16)):
                add(dry, drum('tom'), start + at * beat, gain, pan=0.2 if at == 3.5 else -0.15)
        elif style == 'lofi':  # Lazy and swung: a soft kick and snare, hats a little late.
            for at in (0, 1.75, 2.5):
                add(dry, drum('kick'), start + at * beat, 0.3)
            for at in (1, 3):
                add(dry, drum('clap'), start + at * beat, 0.08)
            for step in range(8):
                add(dry, drum('hat'), start + (step // 2 + (0.62 if step % 2 else 0)) * beat, 0.03, pan=0.25)
        elif style == 'pulse16':  # Steady and modern: four on the floor, sixteenth hats.
            for at in range(4):
                add(dry, drum('kick'), start + at * beat, 0.3)
            for at in (1, 3):
                add(dry, drum('clap'), start + at * beat, 0.08)
            for step in range(16):
                add(dry, drum('hat'), start + step * beat / 4, 0.04 if step % 2 else 0.025, pan=0.3)
    room = np.zeros_like(wet)
    for delay, gain in ((0.113, 0.22), (0.197, 0.16), (0.271, 0.11), (0.353, 0.08)):
        offset = int(delay * RATE)
        room[offset:, 0] += wet[:-offset, 1] * gain
        room[offset:, 1] += wet[:-offset, 0] * gain
    out = dry + wet + room
    out[:tail] += out[total:total + tail]  # The ringing end flows into the start: a seamless loop.
    out = out[:total]
    out *= 10 ** (-20 / 20) / max(float(np.sqrt(np.mean(out ** 2))), 1e-9)  # -20 dBFS RMS
    return np.tanh(out * 1.1) / np.tanh(1.1) if float(np.max(np.abs(out))) > 0.9 else out


# ----- fear: beds and effects with no beat and no tune ------------------------------------------------
# Every looping layer repeats exactly once per loop: tones get a whole number of cycles, noise is shaped in one
# FFT over the whole loop and late sounds wrap round to the start. So the loop point has nothing to click.

def loop_hz(frequency: float, seconds: float) -> float:
    """The nearest frequency that fits a whole number of cycles into the loop."""
    return max(1, round(frequency * seconds)) / seconds


def noise_loop(rng: np.random.Generator, count: int, shape) -> np.ndarray:
    """Noise with the spectrum shape(frequencies), at unit RMS. It wraps round seamlessly.
    White noise is random in its spectrum too, so it is drawn there directly, which saves one FFT."""
    frequencies = np.maximum(np.fft.rfftfreq(count, 1 / RATE), 1.0)
    spectrum = rng.standard_normal(len(frequencies)) + 1j * rng.standard_normal(len(frequencies))
    out = np.fft.irfft(spectrum * shape(frequencies), count)
    return out / max(float(np.sqrt(np.mean(out ** 2))), 1e-12)


def brown(cutoff: float):
    """Brown noise (falling 6 dB an octave) through a gentle low-pass near cutoff. It is also cut below
    about 45 Hz: no speaker gains from that rumble, and its random swells read as soft thuds."""
    return lambda f: 1 / f / np.sqrt(1 + (f / cutoff) ** 4) / np.sqrt(1 + (45 / f) ** 4)


def band(centre: float, octaves: float):
    return lambda f: np.exp(-0.5 * (np.log2(f / centre) / octaves) ** 2)


def add_looped(bus: np.ndarray, sound: np.ndarray, at: float, gain: float = 1.0) -> None:
    """Add sound at a time in seconds; whatever runs past the end comes back in at the start."""
    sound = stereo(sound) if sound.ndim == 1 and bus.ndim == 2 else sound
    index = (int(round(at * RATE)) + np.arange(len(sound))) % len(bus)
    np.add.at(bus, index, sound * gain)


def drift(rng: np.random.Generator, t: np.ndarray, seconds: float, rate: float, depth: float) -> np.ndarray:
    """A slow wobble around 1 that repeats exactly once per loop."""
    return 1 + depth * np.sin(2 * np.pi * loop_hz(rate, seconds) * t + rng.uniform(0, 2 * np.pi))


def wind_noise(rng: np.random.Generator, count: int, seconds: float, low: float, high: float,
               rate: float) -> np.ndarray:
    """Stereo noise whose brightness sweeps between two filters: the sound of moving air."""
    t = np.arange(count) / RATE
    sweep = 0.5 + 0.5 * np.sin(2 * np.pi * loop_hz(rate, seconds) * t + rng.uniform(0, 2 * np.pi))
    sides = [noise_loop(rng, count, brown(low)) * (1 - sweep) + noise_loop(rng, count, brown(high)) * sweep
             for _ in range(2)]
    return np.stack(sides, axis=1)


# Overtones of each cluster voice: they carry the rumble's pitch to laptop and phone speakers.
PAD_HARMONICS = ((1, 1.0), (2, 0.7), (3, 0.5), (4, 0.35), (5, 0.2))


def dread(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Low and sparse: a trembling sub, a detuned minor-second cluster and a dark wind."""
    t = times(seconds)
    tremolo = drift(rng, t, seconds, rng.uniform(0.08, 0.15), 0.3)
    sub = np.sin(2 * np.pi * loop_hz(rng.uniform(38, 46), seconds) * t) * tremolo
    root = midi(int(rng.integers(45, 50)))  # A2 to C#3: low enough to stay a rumble, high enough for a laptop.
    cluster = np.zeros((len(t), 2))
    # Two pads a semitone apart, each a pair of voices 4 cents off. The pair is unequal (1 and 0.7) so its
    # slow beating never cancels to nothing and swells back like a hit.
    for step, pan in ((0, -0.35), (1, 0.35)):
        note = root * 2 ** (step / 12)
        voices = sum(weight * level * np.sin(2 * np.pi * loop_hz(harmonic * note * 2 ** (cents / 1200), seconds) * t
                                             + rng.uniform(0, 6.3))
                     for cents, weight in ((-4, 1.0), (4, 0.7)) for harmonic, level in PAD_HARMONICS) / 2
        cluster += stereo(voices * drift(rng, t, seconds, rng.uniform(0.03, 0.07), 0.4), pan)
    air = wind_noise(rng, len(t), seconds, 300, 600, 0.05) * drift(rng, t, seconds, 0.03, 0.25)[:, None]
    return stereo(sub) * 0.25 + cluster * 0.3 + air * 0.2


def soft_thump(frequency: float = 55.0, duration: float = 0.45) -> np.ndarray:
    """One low heartbeat thump: a short sine that sags in pitch, no click at the start. A faint octave above
    lets a phone speaker, which cannot play 55 Hz, still hear the beat."""
    t = times(duration)
    phase = 2 * np.pi * np.cumsum(frequency * (1.15 - 0.15 * np.minimum(1.0, t / 0.08))) / RATE
    return (np.sin(phase) + 0.3 * np.sin(2 * phase)) * np.exp(-t * 11) * np.minimum(1.0, t / 0.006)


def suspense(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Dread with a low tritone pulse about every 2.2 s and, now and then, a faint double heartbeat."""
    out = dread(seconds, rng)
    root = midi(int(rng.integers(31, 35)))  # G1 to A#1
    count = max(1, round(seconds / 2.2))
    t = times(1.8)
    pulse = sum(level * np.sin(2 * np.pi * root * ratio * harmonic * t)
                for ratio in (1.0, 2 ** 0.5) for harmonic, level in ((1, 1.0), (2, 0.5), (3, 0.25))) / 2
    pulse *= np.minimum(1.0, t / 0.04) * np.exp(-t * 2.6)  # A 40 ms swell in, so it is a pulse and not a hit.
    level = float(np.sqrt(np.mean(out ** 2)))
    for beat in range(count):
        add_looped(out, pulse, beat * seconds / count, level * 2.2)
    thump = soft_thump()
    double = np.zeros(int(0.28 * RATE) + len(thump))
    double[:len(thump)] += thump
    double[int(0.28 * RATE):] += thump * 0.7
    peak = float(np.max(np.abs(out)))
    for at in rng.uniform(0, seconds, max(1, round(seconds / 20))):
        add_looped(out, double, float(at), peak * 10 ** (-18 / 20))
    return out


def bell(frequency: float, duration: float = 5.0) -> np.ndarray:
    """A soft, slightly out-of-tune bell: inharmonic partials, a gentle strike, a long fade."""
    t = times(duration)
    partials = ((1.0, 1.0, 0.9), (2.01, 0.4, 1.6), (2.76, 0.25, 2.4), (4.07, 0.1, 3.6))
    tone = sum(level * np.sin(2 * np.pi * frequency * ratio * t) * np.exp(-t * decay)
               for ratio, level, decay in partials)
    return tone * np.minimum(1.0, t / 0.02) * np.minimum(1.0, (duration - t) / 0.5)


def eerie(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """High glassy tones that drift in and out, a few lonely bells, and room tone underneath."""
    t = times(seconds)
    count = len(t)
    wet = np.zeros((count, 2))
    for _ in range(5):
        note = rng.uniform(1400, 3000)
        glass = sum(np.sin(2 * np.pi * loop_hz(note * 2 ** (cents / 1200), seconds) * t) for cents in (-3, 3)) / 2
        rate = loop_hz(rng.uniform(0.02, 0.07), seconds)
        fade = (0.5 + 0.5 * np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.3))) ** 2  # Mostly faint, now and then near.
        wet += stereo(glass * fade, rng.uniform(-0.7, 0.7)) * 0.1
    scale = (64, 65, 67, 70, 71, 74, 76)  # Mostly minor seconds and tritones apart.
    for at in np.sort(rng.uniform(0, seconds, max(1, round(seconds / 9)))):
        note = midi(int(rng.choice(scale))) * 2 ** (rng.uniform(-25, 25) / 1200)
        add_looped(wet, stereo(bell(note), rng.uniform(-0.6, 0.6)), float(at), 0.2)
    room = np.zeros_like(wet)
    for delay, gain in ((0.131, 0.35), (0.223, 0.28), (0.367, 0.2), (0.541, 0.14), (0.79, 0.09)):
        room[:, 0] += np.roll(wet[:, 1], int(delay * RATE)) * gain  # np.roll wraps, so the echo loops too.
        room[:, 1] += np.roll(wet[:, 0], int(delay * RATE)) * gain
    hum = np.sin(2 * np.pi * loop_hz(rng.uniform(50, 62), seconds) * t) * drift(rng, t, seconds, 0.04, 0.3)
    under = wind_noise(rng, count, seconds, 180, 300, 0.03)
    return wet + room + under * 0.12 + stereo(hum) * 0.06


def fear_bed(mood: str, variant: int = 1, seconds: float = 64.0) -> np.ndarray:
    """One seeded variant of a fear bed, a seamless loop at the same loudness as the other beds."""
    rng = np.random.default_rng(1000 * (FEAR_MOODS.index(mood) + 1) + variant)
    out = {'dread': dread, 'suspense': suspense, 'eerie': eerie}[mood](seconds, rng)
    out *= 10 ** (MUSIC[mood]['rms'] / 20) / max(float(np.sqrt(np.mean(out ** 2))), 1e-9)
    return np.tanh(out * 1.1) / np.tanh(1.1) if float(np.max(np.abs(out))) > 0.9 else out


def fade_ends(audio: np.ndarray, start: float = 0.004, end: float = 0.02) -> np.ndarray:
    head, tail = int(start * RATE), int(end * RATE)
    audio[:head] *= np.linspace(0, 1, head)[:, None]
    audio[-tail:] *= np.linspace(1, 0, tail)[:, None]
    return audio


def boom(duration: float = 1.2, seed: int = 17) -> np.ndarray:
    """A deep hit for after a reveal: a sine falling from 55 to 30 Hz with a dull noise thud."""
    t = times(duration)
    frequency = 30 + 25 * np.exp(-t * 3.5)
    tone = np.sin(2 * np.pi * np.cumsum(frequency) / RATE) * np.exp(-t * 2.8)
    thud = noise_loop(np.random.default_rng(seed), len(t), brown(160)) * np.exp(-t * 9) * 0.6
    mono = np.tanh(1.4 * normalize(tone + thud)) * np.minimum(1.0, t / 0.005)
    return normalize(fade_ends(stereo(mono)))


def swell(duration: float = 2.0, seed: int = 19) -> np.ndarray:
    """Reversed pink-noise tail: it breathes in towards the moment it stops."""
    rng = np.random.default_rng(seed)
    t = times(duration)
    def pink(f):
        return (f > 30) / np.sqrt(f) / np.sqrt(1 + (f / 3000) ** 4)

    tail = np.stack([noise_loop(rng, len(t), pink) for _ in range(2)], axis=1) * np.exp(-t * 2.6)[:, None]
    return normalize(fade_ends(tail[::-1].copy(), 0.01, 0.06))


def heartbeat(beats: int = 4, gap: float = 0.28, period: float = 0.95) -> np.ndarray:
    """Four slow heartbeats: two 55 Hz thumps 0.28 s apart each time."""
    thump, second = soft_thump(), int(gap * RATE)
    out = np.zeros(int(round((beats - 1) * period * RATE)) + second + len(thump))
    for beat in range(beats):
        start = int(round(beat * period * RATE))
        out[start:start + len(thump)] += thump
        out[start + second:start + second + len(thump)] += thump * 0.7
    return normalize(fade_ends(stereo(out)))


def static(duration: float = 0.6, seed: int = 23) -> np.ndarray:
    """A burst of radio static with crackle, for a recording, a call or a radio in the story."""
    rng = np.random.default_rng(seed)
    t = times(duration)
    hiss = noise_loop(rng, len(t), band(2500, 1.1))
    crackle = noise_loop(rng, len(t), band(4000, 1.5)) * (rng.random(len(t)) < 0.004) * 6
    flutter = 0.65 + 0.35 * np.sign(np.sin(2 * np.pi * 13 * t + rng.uniform(0, 6.3)))
    flutter = np.convolve(flutter, np.ones(240) / 240, mode='same')  # 5 ms edges: a flutter, not clicks.
    mono = (hiss * flutter + crackle) * np.minimum(1.0, t / 0.01) * np.minimum(1.0, (duration - t) / 0.03)
    return normalize(stereo(mono))


def ambience(audio: np.ndarray, rms_db: float) -> np.ndarray:
    return audio * 10 ** (rms_db / 20) / max(float(np.sqrt(np.mean(audio ** 2))), 1e-12)


def roomtone(seconds: float = 60.0, seed: int = 29) -> np.ndarray:
    """Faint low air for every silence, so a fear video never drops to digital silence. Loops seamlessly."""
    rng = np.random.default_rng(seed)
    count = int(round(seconds * RATE))
    return ambience(np.stack([noise_loop(rng, count, brown(250)) for _ in range(2)], axis=1), -45)


def wind(seconds: float = 60.0, seed: int = 31) -> np.ndarray:
    """Outdoor wind with slow gusts: band-passed noise that swells and brightens. Loops seamlessly."""
    rng = np.random.default_rng(seed)
    count = int(round(seconds * RATE))
    t = np.arange(count) / RATE
    gusts = sum(np.sin(2 * np.pi * loop_hz(rate, seconds) * t + rng.uniform(0, 6.3)) * depth
                for rate, depth in ((0.07, 0.5), (0.13, 0.3), (0.31, 0.15)))
    gusts = np.clip(0.55 + gusts * 0.5, 0.08, None)
    sides = [noise_loop(rng, count, band(350, 0.8)) * (1 - gusts / 2)
             + noise_loop(rng, count, band(900, 0.7)) * gusts / 2 for _ in range(2)]
    return ambience(np.stack(sides, axis=1) * gusts[:, None], -30)


def cluster(duration: float = 4.0) -> np.ndarray:
    """A low, unresolved tone for the pause after a chill beat (device D4): a minor second and a tritone over G,
    all between 150 and 500 Hz so a phone speaker plays it, with a quick swell in and a long fade."""
    t = times(duration)
    partials = ((98.0, 0.18), (196.0, 1.0), (207.65, 0.8), (277.18, 0.7), (392.0, 0.22), (415.3, 0.18))
    tone = sum(level * np.sin(2 * np.pi * frequency * t + 0.7 * number)
               for number, (frequency, level) in enumerate(partials))
    shape = np.minimum(1.0, t / 0.35) ** 2 * np.minimum(1.0, (duration - t) / 1.6)
    return normalize(fade_ends(np.stack([tone * shape, np.roll(tone, 240) * shape], axis=1)), 0.85)


# ----- music families (owner rule 10): a bed for every mood of every family ----------------------------------
# longform.MUSIC_FAMILIES is the one niche/genre -> music map; these make a bed for each of its moods that the
# beds above do not cover. They are made the first time a video asks for one (family_bed_file), not in
# ensure_pack, so the explainer pack stays exactly as it was.

@lru_cache(maxsize=64)
def piano(note: int, length: float) -> np.ndarray:
    """A soft piano-like note: a quick strike, bright at first, then a long warm decay."""
    t = times(length)
    frequency = midi(note)
    tone = sum(level * np.sin(2 * np.pi * frequency * harmonic * t) * np.exp(-t * decay)
               for harmonic, level, decay in ((1, 1.0, 1.6), (2, 0.45, 2.6), (3, 0.2, 3.8), (4, 0.08, 5.5)))
    return tone * np.minimum(1.0, t / 0.004) * np.minimum(1.0, (length - t) / 0.08)


FAMILY_MUSIC = {
    'epic_history': {'bpm': 72, 'drums': 'epic', 'arp': False, 'pad': 0.14,
                     'chords': ((33, 57, 60, 64), (29, 57, 60, 65), (36, 55, 60, 64), (31, 55, 59, 62))},
    'wonder': {'bpm': 64, 'drums': None, 'arp_octave': 24, 'arp_gain': 0.05, 'pad': 0.12,
               'chords': ((36, 52, 55, 59), (38, 54, 57, 62), (40, 55, 59, 64), (41, 57, 60, 64))},
    'curious_light': {'bpm': 100, 'drums': 'soft', 'arp_decay': 12.0, 'arp_gain': 0.08,
                      'chords': ((41, 57, 60, 64), (43, 55, 59, 62), (40, 55, 59, 64), (45, 57, 60, 64))},
    'tech_pulse': {'bpm': 108, 'drums': 'pulse16', 'arp_steps': 16, 'arp_decay': 14.0, 'arp_gain': 0.06,
                   'chords': ((38, 53, 57, 62), (34, 53, 58, 62), (41, 53, 57, 60), (36, 52, 55, 60))},
    'chill_lofi': {'bpm': 74, 'drums': 'lofi', 'arp': False, 'pad': 0.09, 'piano': True,
                   'chords': ((38, 53, 57, 60, 64), (43, 53, 57, 59, 64), (36, 52, 55, 59, 62),
                              (45, 55, 60, 64, 67))},
    'quirky': {'bpm': 116, 'drums': 'pop', 'arp_decay': 16.0, 'arp_gain': 0.09,
               'chords': ((36, 52, 55, 60), (40, 56, 59, 62), (41, 53, 57, 60), (43, 53, 55, 59))},
    'emotional_piano': {'bpm': 66, 'drums': None, 'arp': False, 'pad': 0.06, 'piano': True,
                        'chords': ((45, 57, 60, 64), (41, 57, 60, 65), (36, 55, 60, 64), (43, 55, 59, 62))},
    'sleep_ambient': {'bpm': 48, 'drums': None, 'arp': False, 'bass': False, 'pad': 0.13,
                      'chords': ((36, 52, 55, 59), (45, 52, 55, 60), (41, 52, 57, 60), (43, 50, 55, 59))},
}
TEXTURE_BPM = 60  # Textures have no beat; 16 bars at 60 make a 64 s loop, like the fear beds.


def case_file(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """An investigation: a low drone, a clock ticking once a second, and now and then a low, lonely note."""
    out = dread(seconds, rng) * 0.6
    tick = noise_loop(rng, int(0.012 * RATE), band(3200, 0.6)) * np.exp(-np.arange(int(0.012 * RATE)) / RATE * 400)
    beats = max(1, round(seconds))
    for beat in range(beats):  # Tick, tock: the second a little lower and softer.
        sound = tick if beat % 2 == 0 else np.interp(np.arange(len(tick)) * 0.8, np.arange(len(tick)), tick)
        add_looped(out, stereo(sound, 0.2), beat * seconds / beats, 0.035 if beat % 2 == 0 else 0.025)
    for at in np.arange(rng.uniform(0, 4), seconds, 8.0):
        note = midi(int(rng.choice((40, 43, 44, 47))))
        add_looped(out, stereo(bell(note, 6.0), rng.uniform(-0.4, 0.4)), float(at), 0.12)
    return out


def cold(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Cold and sparse: thin high air, two faint glassy tones, and a low piano note every ten seconds or so."""
    t = times(seconds)
    count = len(t)
    out = wind_noise(rng, count, seconds, 700, 1600, 0.03) * 0.12
    for _ in range(2):
        note = rng.uniform(880, 1320)
        glass = np.sin(2 * np.pi * loop_hz(note, seconds) * t)
        out += stereo(glass * (0.5 + 0.5 * np.sin(2 * np.pi * loop_hz(0.03, seconds) * t + rng.uniform(0, 6.3))) ** 3,
                      rng.uniform(-0.6, 0.6)) * 0.04
    for at in np.arange(rng.uniform(0, 5), seconds, 10.0):
        note = int(rng.choice((45, 48, 50, 52, 53)))
        add_looped(out, stereo(piano(note, 6.0), rng.uniform(-0.5, 0.5)), float(at), 0.2)
    room = np.zeros_like(out)
    for delay, gain in ((0.21, 0.3), (0.43, 0.2), (0.77, 0.12)):
        room[:, 0] += np.roll(out[:, 1], int(delay * RATE)) * gain
        room[:, 1] += np.roll(out[:, 0], int(delay * RATE)) * gain
    hum = np.sin(2 * np.pi * loop_hz(110.0, seconds) * t) * drift(rng, t, seconds, 0.05, 0.4)
    return out + room + stereo(hum) * 0.03


def folk_ritual(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Old and ritual: a reedy drone on a root and its fifth, a slow frame drum, and sparse modal plucks."""
    t = times(seconds)
    root = midi(int(rng.integers(38, 42)))
    out = np.zeros((len(t), 2))
    for ratio, pan in ((1.0, -0.3), (1.5, 0.3)):
        frequency = loop_hz(root * ratio, seconds)
        wobble = 0.002 * np.sin(2 * np.pi * loop_hz(4.5, seconds) * t)
        phase = 2 * np.pi * frequency * t + 2 * np.pi * frequency * np.cumsum(wobble) / RATE
        reed = sum(np.sin(harmonic * phase) / harmonic for harmonic in range(1, 9))
        out += stereo(reed * drift(rng, t, seconds, 0.05, 0.25), pan) * 0.12
    drum = soft_thump(70.0, 0.5)
    bar = 2.0
    bars = max(1, round(seconds / bar))
    for number in range(bars):
        for at, gain in ((0.0, 0.5), (0.75, 0.3), (1.0, 0.38)):
            add_looped(out, drum, number * seconds / bars + at, gain)
    scale = (0, 1, 3, 5, 7, 8, 10)  # Phrygian: dark and old.
    for at in np.arange(rng.uniform(0, 3), seconds, 3.2):
        note = int(round(12 * np.log2(root / 440.0) + 69)) + 12 + int(rng.choice(scale))
        add_looped(out, stereo(pluck(note, 1.6, 2.5), rng.uniform(-0.5, 0.5)), float(at), 0.12)
    return out


TEXTURES = {'case_file': case_file, 'cold': cold, 'folk_ritual': folk_ritual}


def family_bed(mood: str) -> np.ndarray:
    """The made bed for a family mood (FAMILY_MUSIC or TEXTURES), a seamless loop at the beds' loudness
    (BED_LOUDNESS, -18.2 LUFS, measured the BS.1770 way), so it mixes like every other bed."""
    from longedit import BED_LOUDNESS, loudness  # noqa: PLC0415  (longedit never imports sounds)
    out = music(mood)
    out = out * 10 ** ((BED_LOUDNESS - loudness(out, RATE)) / 20)
    return np.tanh(out * 1.1) / np.tanh(1.1) if float(np.max(np.abs(out))) > 0.9 else out


# A fear video gets no whooshes, pops or dings (PLAN 6.3); these replace them.
FEAR_EFFECTS = {
    'boom_1': boom,
    'swell_1': swell,
    'heartbeat_1': heartbeat,
    'static_1': static,
    'roomtone_1': roomtone,
    'wind_1': wind,
}


# Chill beats (longedit.chill_design, device D4): kept apart so the fear pack lists stay as they were.
CHILL_EFFECTS = {'cluster_1': cluster}


EFFECTS = {
    'whoosh_1': lambda: whoosh(0.5, 7),
    'whoosh_2': lambda: whoosh(0.42, 11, rise=0.55),
    'pop_1': pop,
    'ding_1': ding,
    'impact_1': impact,
    'riser_1': riser,
}


def _write(path: Path, audio: np.ndarray) -> None:
    fd, temp = tempfile.mkstemp(prefix='.sound-', suffix='.wav', dir=path.parent)
    os.close(fd)
    try:
        write_wav(Path(temp), np.clip(audio, -1.0, 1.0), RATE)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def bed_files(beds: Path, mood: str) -> list[Path]:
    if mood in FEAR_MOODS:
        return [beds / f'{mood}-{variant}.wav' for variant in range(1, VARIANTS + 1)]
    return [beds / f'{mood}.wav']


def mixable(path: Path, cache: Path) -> Path | None:
    """path if it is already a 48 kHz 16-bit WAV (all the long-video mixer reads), else a copy FFmpeg made
    once in cache. None if FFmpeg cannot read it."""
    if path.suffix.lower() == '.wav':
        try:
            with wave.open(str(path), 'rb') as stream:
                if (stream.getframerate(), stream.getsampwidth()) == (RATE, 2):
                    return path
        except (wave.Error, EOFError, OSError):
            pass
    copy = cache / f'{path.name}.wav'  # a.mp3 -> a.mp3.wav, so a.mp3 and a.ogg never share a copy.
    if copy.is_file() and copy.stat().st_mtime >= path.stat().st_mtime:
        return copy
    cache.mkdir(parents=True, exist_ok=True)
    temp = cache / f'.{copy.name}'
    try:
        subprocess.run([executable('ffmpeg'), '-y', '-v', 'error', '-i', str(path), '-ac', '2', '-ar', str(RATE),
                        '-c:a', 'pcm_s16le', '-f', 'wav', str(temp)], check=True, capture_output=True, timeout=300)
        os.replace(temp, copy)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None
    finally:
        temp.unlink(missing_ok=True)
    return copy


def own_files(folder: Path, cache: Path) -> list[Path]:
    """Audio files the user put in one folder, sorted, each as a WAV the mixer reads; none if no folder."""
    if not folder.is_dir():
        return []
    found = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in AUDIO_TYPES)
    return [ready for ready in (mixable(path, cache) for path in found) if ready]


def ensure_pack(folder: Path = GENERATED, *, force: bool = False, user: Path | None = USER_ASSETS) -> dict:
    """Make any missing effect or music file; returns their paths.

    'sfx' and 'music' are what explainer videos always used ('music' also maps each fear mood to its first made
    bed, which sits at the usual bed loudness). 'fear' lists every fear bed and effect with the user's own files
    from user/music/<mood>/ and user/sfx/<effect>/ ahead of the made ones; a file that is not a 48 kHz 16-bit
    WAV is listed as a copy converted once into folder/own/. user=None leaves the user's folders out."""
    with _lock, ThreadPoolExecutor(max_workers=3) as pool:
        effects, beds = folder / 'sfx', folder / 'music'
        effects.mkdir(parents=True, exist_ok=True)
        beds.mkdir(parents=True, exist_ok=True)
        # The other fear variants are made on worker threads while the rest is made here (numpy lets go of the
        # GIL), which halves the time of a full pack. music(mood) makes every first file, here, as before.
        later = {path: pool.submit(fear_bed, mood, variant) for mood in FEAR_MOODS
                 for variant, path in enumerate(bed_files(beds, mood), 1)
                 if variant > 1 and (force or not path.is_file())}
        for name, make in {**EFFECTS, **FEAR_EFFECTS, **CHILL_EFFECTS}.items():
            if force or not (effects / f'{name}.wav').is_file():
                _write(effects / f'{name}.wav', make())
        for mood in MOODS:
            path = bed_files(beds, mood)[0]
            if force or not path.is_file():
                _write(path, music(mood))
        for path, job in later.items():
            _write(path, job.result())
        if not (folder / 'README.txt').is_file():
            (folder / 'README.txt').write_text(README, encoding='utf-8')
        licences = None if user is None else user / 'README-licences.txt'
        if licences and (not licences.is_file() or licences.read_text(encoding='utf-8') != LICENCES):
            licences.parent.mkdir(parents=True, exist_ok=True)
            licences.write_text(LICENCES, encoding='utf-8')

        def mine(kind: str, name: str) -> list[Path]:
            return [] if user is None else own_files(user / kind / name, folder / 'own' / kind / name)

        fear_music = {mood: mine('music', mood) + bed_files(beds, mood) for mood in FEAR_MOODS}
        fear_sfx = {category: mine('sfx', category) + sorted(effects.glob(f'{category}_*.wav'))
                    for category in (name.split('_')[0] for name in FEAR_EFFECTS)}
        chill_sfx = {category: mine('sfx', category) + sorted(effects.glob(f'{category}_*.wav'))
                     for category in (name.split('_')[0] for name in CHILL_EFFECTS)}
    categories = sorted({name.split('_')[0] for name in EFFECTS})
    return {'sfx': {category: sorted(effects.glob(f'{category}_*.wav')) for category in categories},
            'music': {mood: bed_files(beds, mood)[0] for mood in MOODS},
            'fear': {'music': fear_music, 'sfx': fear_sfx}, 'chill': chill_sfx}


def bed_for(pack: dict, mood: str, title: str) -> Path | None:
    """The bed for one video. A fear mood uses the user's own tracks if it has any (their loudness is theirs:
    measure it), else one made variant. The title picks which, the same way every time (crc32: Python's
    hash() changes from run to run), so uploads don't all share one bed. Any other mood gets its one bed."""
    choices = pack.get('fear', {}).get('music', {}).get(mood)
    if not choices:
        return pack.get('music', {}).get(mood)
    choices = [path for path in choices if path.parent.name == mood] or choices
    return choices[zlib.crc32(str(title or '').encode('utf-8')) % len(choices)]


EXPLAINER_MOODS = MOODS[:5]  # The beds every explainer pack has (pack['music']).
# A fear story's chapters: words in the niche, title or topic that say which kind of case it is.
_LEGEND = re.compile(r'\b(?:legends?|folk\w*|ritual\w*|witch\w*|pagan|cults?|curse[ds]?|myths?|occult|'
                     r'superstition\w*|demon\w*|exorcis\w*)\b', re.I)
_CRIME = re.compile(r'\b(?:murder\w*|killers?|killings?|homicides?|true[- ]crime|cold cases?|crimes?|police|'
                    r'detectives?|investigat\w*|trials?|unsolved|missing|disappear\w*|serial)\b', re.I)


def _music_map() -> tuple[dict, tuple]:
    """longform's MUSIC_FAMILIES and MUSIC_NICHE_WORDS: the one niche/genre -> music map (owner rule 10)."""
    try:
        import longform  # noqa: PLC0415  (heavy, and only needed when a video's music is chosen)
    except Exception:  # noqa: BLE001  (no map: every video keeps the mood its plan chose)
        return {}, ()
    return dict(getattr(longform, 'MUSIC_FAMILIES', None) or {}), tuple(getattr(longform, 'MUSIC_NICHE_WORDS', None) or ())


def music_family(niche: str, genre: str | None = None) -> str:
    """The music family of a video, from its genre and niche first (owner rule 10): a fear story is 'fear'
    whatever its niche words; any other niche is matched against longform.MUSIC_NICHE_WORDS in order (sad before
    history, sleep before science...), and a niche nothing recognises gets 'general'. genre None detects it
    from the niche the way runs do (genre.detect_genre)."""
    families, words = _music_map()
    if genre is None:
        import genre as genres  # noqa: PLC0415
        genre = genres.detect_genre(niche or '')
    if genre == 'fear' and 'fear' in families:
        return 'fear'
    text = ' '.join(str(niche or '').lower().split())
    for family, pattern in words:
        if family in families and family != 'fear' and re.search(rf'\b(?:{pattern})\b', text, re.I):
            return family
    return 'general' if 'general' in families else next(iter(families), 'general')


def family_moods(family: str) -> tuple[str, ...]:
    """The moods a family's music may take (longform.MUSIC_FAMILIES); () when there is no map."""
    return tuple(_music_map()[0].get(family) or ())


def section_moods(plan: dict, count: int | None = None, *, niche: str = '', genre: str | None = None,
                  family: str | None = None) -> list[str]:
    """One music mood per chapter, inside the video's family, following the story (owner rule 10).

    A chapter's own music brief (plan['chapters'][i]['music']['mood']) wins when it belongs to the family.
    Otherwise, in a fear story: the cold open is eerie, the body alternates case_file and dread (a crime),
    folk_ritual and dread (a legend) or dread and eerie (a haunting), the best chapter builds on suspense and the
    last chapter ends cold. Any other family keeps the plan's mood when the family has it (else the family's
    first), alternating with the family's next mood chapter by chapter and ending on the main one, as videos
    always did; two chapters or fewer keep one mood. Without a map the plan's mood plays throughout."""
    plan = plan or {}
    chapters = [chapter if isinstance(chapter, dict) else {} for chapter in plan.get('chapters') or []]
    count = int(count or len(chapters) or 1)
    if genre is None:
        import genre as genres  # noqa: PLC0415
        genre = genres.of(plan) if plan.get('genre') else genres.detect_genre(niche or '')
    family = family or music_family(niche, genre)
    moods = family_moods(family)
    base = str(plan.get('mood') or '')
    if not moods:
        return [base] * count
    primary = base if base in moods else moods[0]
    if family == 'fear':
        text = ' '.join(str(plan.get(key) or '') for key in ('topic', 'title', 'keyword')) + ' ' + str(niche or '')
        legend = plan.get('resolution') == 'legend' or bool(_LEGEND.search(text))
        crime = bool(_CRIME.search(text)) and not legend
        pair = [mood for mood in (('folk_ritual', 'dread') if legend else ('case_file', 'dread') if crime
                                  else ('dread', 'eerie')) if mood in moods] or [primary]
        best = plan.get('best_chapter')
        chosen = []
        for index in range(count):
            mood = pair[(index - 1) % len(pair)]
            if index == 0 and 'eerie' in moods:
                mood = 'eerie'
            elif count > 2 and index == count - 1 and 'cold' in moods:
                mood = 'cold'
            elif isinstance(best, int) and index + 1 == best and 'suspense' in moods:
                mood = 'suspense'
            chosen.append(mood)
    else:
        companion = next((mood for mood in moods[moods.index(primary) + 1:] + moods if mood != primary), primary)
        chosen = [primary if count <= 2 or index % 2 == 0 or index == count - 1 else companion
                  for index in range(count)]
    for index, chapter in enumerate(chapters[:count]):
        brief = chapter.get('music')
        wish = brief.get('mood') if isinstance(brief, dict) else None
        if wish in moods:
            chosen[index] = wish
    return chosen


# The settings the music bank's tracks were made for (tools/music_briefs.json), and the words that place a chapter in one.
SETTINGS = {
    'sea': r'seas?|ocean|ships?|boats?|schooner|lighthouse|island|sails?|sailors?|waves?|harbou?r|aboard|deck|shore|beach|drown\w*',
    'desert': r'deserts?|sands?|dunes?|sahara|oasis|cactus|canteens?|thirst\w*',
    'snow': r'snow\w*|ice|icy|frozen|freez\w+|blizzard|avalanche|glacier|arctic|antarctic\w*|skis?|summit|mountains?',
    'forest': r'forests?|woods|jungle|trees?|trail|cabin|swamp|campsite',
    'rural': r'farm\w*|villages?|barns?|cottage|meadow|fields?|hayloft|well',
    'house': r'houses?|bedrooms?|kitchen|stairs|staircase|attic|cellar|parlou?r|basement|hallway|sofa',
    'industrial': r'factory|mines?|miners?|mill|engines?|bombers?|aircraft|planes?|cockpit|hangar|railway|trains?|locomotive|propellers?|runway',
    'institution': r'hospital|asylum|prison\w*|jail|cells?|schools?|courtroom|trial|jury|laboratory|orphanage|ward',
    'church': r'church\w*|priests?|convent|monks?|nuns?|chapel|abbey|cathedral|altar|graveyard|cemetery',
    'city-night': r'city|streets?|alleys?|apartments?|downtown|taxi|subway|hotel|nightclub|pavement|sidewalk',
}
_SETTING_WORDS = {name: re.compile(rf'\b(?:{words})\b', re.I) for name, words in SETTINGS.items()}


def setting_of(text: str, story: str = '') -> str:
    """Where a stretch of the script plays ('desert', 'sea', 'house'...), so its music is not chosen by mood alone: a story in the
    Sahara once had tracks made for snow and for a church. The whole story counts a little too; '' when nothing says it."""
    size = max(1.0, len(str(story).split()) / max(1, len(str(text).split())))
    points = {name: len(words.findall(str(text))) + 0.5 * len(words.findall(str(story))) / size for name, words in _SETTING_WORDS.items()}
    best = max(points, key=points.get)
    return best if points[best] >= 2 else ''


def music_cues(moods: list[str], texts: list[str] | None = None) -> list[dict]:
    """Chapter moods (section_moods) as cues for musicbank.pick: chapters in a row with one mood are one cue
    (one track that plays on), numbered from 1. With the chapters' texts each cue also says its setting."""
    cues: list[dict] = []
    for number, mood in enumerate(moods, 1):
        if cues and cues[-1]['mood'] == mood:
            cues[-1]['chapters'].append(number)
        else:
            cues.append({'cue': f'C{len(cues) + 1}', 'chapters': [number], 'mood': mood})
    for cue in cues if texts and any(texts) else ():
        setting = setting_of(' '.join(texts[number - 1] for number in cue['chapters'] if number <= len(texts)), ' '.join(texts))
        if setting:
            cue['setting'] = setting
    return cues


def family_bed_file(mood: str, folder: Path = GENERATED / 'music') -> Path:
    """The made bed of a family mood as a WAV in folder, made the first time it is asked for."""
    path = Path(folder) / f'{mood}.wav'
    if not path.is_file():
        with _lock:
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                _write(path, family_bed(mood))
    return path


def synth_beds(mood: str, folder: Path = GENERATED / 'music') -> list[Path]:
    """Every bed this app makes for a mood, made if missing: a fear mood's three variants, an explainer mood's
    bed, or a family mood's bed. [] for a mood nothing here makes (musicbank's last resort)."""
    folder = Path(folder)
    if mood in MOODS:
        files = bed_files(folder, mood)
        if not all(path.is_file() for path in files):
            ensure_pack(folder.parent, user=None)
        return [path for path in files if path.is_file()]
    if mood in FAMILY_MUSIC or mood in TEXTURES:
        return [family_bed_file(mood, folder)]
    return []


def bed_for_mood(pack: dict, mood: str, title: str, *, user: Path | None = USER_ASSETS) -> Path | None:
    """The bed for one chapter mood of one video, for any family. A fear mood: bed_for (the user's own tracks,
    else a made variant picked by the title). An explainer mood: its pack bed, as always. A family mood: the
    user's own files in user/music/<mood>/ first (picked by the title), else its made bed, made next to the
    pack's beds the first time. None when the pack has no beds on disk (a test's fake pack) or the mood is
    unknown."""
    if mood in FEAR_MOODS:
        return bed_for(pack, mood, title)
    if mood in MOODS:
        return pack.get('music', {}).get(mood)
    if mood not in FAMILY_MUSIC and mood not in TEXTURES:
        return None
    made = [Path(path) for path in (pack.get('music') or {}).values() if path]
    if not made:
        return None
    beds = made[0].parent
    if user is not None:
        own = own_files(Path(user) / 'music' / mood, beds.parent / 'own' / 'music' / mood)
        if own:
            return own[zlib.crc32(str(title or '').encode('utf-8')) % len(own)]
    return family_bed_file(mood, beds)


def effects_for(pack: dict, genre: str = 'explainer') -> dict:
    """The effects a video's sound design picks from: a fear video gets the fear effects and the chill tone,
    an explainer its usual whooshes, risers, hits and pops."""
    if genre == 'fear':
        return {**(pack.get('fear') or {}).get('sfx', {}), **(pack.get('chill') or {})}
    return dict(pack.get('sfx') or {})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--force', action='store_true', help='Make every file again.')
    args = parser.parse_args()
    pack = ensure_pack(force=args.force)
    for category, paths in pack['sfx'].items():
        print(f'{category}: {", ".join(path.name for path in paths)}')
    print('music: ' + ', '.join(path.name for path in pack['music'].values()))
    for category, paths in pack['fear']['sfx'].items():
        print(f'fear {category}: {", ".join(path.name for path in paths)}')
    for mood, paths in pack['fear']['music'].items():
        print(f'fear music {mood}: {", ".join(path.name for path in paths)}')
    print(f'Saved in {GENERATED}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
