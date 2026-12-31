"""Turns a recording of the owner talking into the app's voice sample. Everything happens on this computer.

    .\\.venv\\Scripts\\python.exe tools\\voice_sample\\voice_sample.py "C:\\path\\recording.m4a"

writes youtuber/data/voice_sample.txt (200-300 words, the way they were said) and prints how the speaker talks: sentence
length, joining words, contractions, words a minute, pauses. The story engine reads that file to match the rhythm.

    ... voice_sample.py --clips "C:\\path\\long recording.m4a"

cuts longer recordings into clean clips with their words (models/voice_training/, which is never published), for later
voice or style training. This script trains nothing.

Both ask first whether the speaker is the owner or has agreed. The words come from the app's own faster-whisper model,
offline; m4a, mp3, wav and ogg are read by the PyAV library that faster-whisper already brings. README.md is the
beginner's guide.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from local_runtime import ROOT, offline  # noqa: E402

SAMPLE_FILE = ROOT / 'youtuber' / 'data' / 'voice_sample.txt'
MODEL_DIR = ROOT / 'models' / 'faster-whisper-large-v3'
# models/ is git-ignored, is never served by the app and never goes into a video or an upload.
CLIPS_DIR = ROOT / 'models' / 'voice_training'
KINDS = ('.m4a', '.mp3', '.wav', '.ogg')
LEAST, MOST = 200, 300  # Words in the sample.
WHISPER_RATE, CLIP_RATE = 16000, 24000
# Whisper tidies speech up by itself; a prompt that talks like a person keeps the "so", "like" and "um" in. Its sentences
# are short, because Whisper copies them: after a prompt of one long sentence it wrote commas where there were full stops.
TALK = "Um, so I was walking home. It was, like, really late, you know. And, uh, I stopped. I'm thinking, okay. That's weird."
SOUNDS = frozenset('um umm uh uhh uhm er erm hmm mm mmm ah'.split())  # Left out of the sample unless --keep-fillers.
FILLERS = ('you know', 'i mean', 'kind of', 'sort of', 'like', 'basically', 'actually', 'literally', 'okay', 'right', 'well')
JOINERS = frozenset('''and but so then because cause when while until before after or if that which who though although since
where as anyway plus'''.split())
CONTRACTION = re.compile(r"^(?:\w+(?:n't|'(?:s|m|re|ve|ll|d))|gonna|wanna|gotta|kinda|dunno|'cause)$")
NOUN_S = re.compile(r"^(?!(?:it|he|she|that|there|here|what|who|where|how|let|everyone|someone|nobody|everybody|one)'s$)\w+'s$")
SHORT, LONG = 6, 20  # Words: a short sentence, a long running one.
PAUSE = 0.25  # Seconds: a shorter gap is only the edge of a sound.
CLIP_SHORTEST, CLIP_LONGEST = 3.0, 12.0
CLIP_SURE = 0.6  # The mean certainty of a clip's words: below it the text may not be what was said.


class SampleError(RuntimeError):
    """Something the person can put right. The message is shown as it is."""


# ----- the recording --------------------------------------------------------------------------------------------

def read_audio(path: Path, rate: int = WHISPER_RATE) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise SampleError(f'There is no file at {path}. Check the name, and keep the quote marks around it.')
    if path.suffix.lower() not in KINDS:
        raise SampleError(f'{path.name} is not a kind of recording this can read. Use {", ".join(kind[1:] for kind in KINDS)}.')
    from faster_whisper.audio import decode_audio  # noqa: PLC0415 - a second to import; --help must not wait for it
    try:
        audio = decode_audio(str(path), sampling_rate=rate)
    except Exception as exc:  # noqa: BLE001 - PyAV has many errors, and they all mean this to the person
        raise SampleError(f'{path.name} could not be read ({type(exc).__name__}). Record it again, or save it as mp3 or wav.') from None
    if len(audio) < rate or float(np.max(np.abs(audio), initial=0.0)) < 0.003:
        raise SampleError(f'{path.name} is empty or almost silent.')
    return audio


def load_model(folder: Path = MODEL_DIR, gpu: bool = False):
    """The app's own Whisper model, from disk. The processor by default: a video may be using the graphics card."""
    folder = Path(folder)
    if not (folder / 'model.bin').is_file():
        raise SampleError(f'The speech model is not in {folder}. Run setup.ps1 first.')
    offline()
    if gpu:
        from local_runtime import prepare_cuda  # noqa: PLC0415
        prepare_cuda()
    from faster_whisper import WhisperModel  # noqa: PLC0415
    return WhisperModel(str(folder), device='cuda' if gpu else 'cpu', compute_type='int8_float16' if gpu else 'int8',
                        cpu_threads=max(2, min(8, (os.cpu_count() or 4) // 2)), local_files_only=True)


def transcribe(model, audio: np.ndarray, language: str | None = None) -> tuple[list[dict], str]:
    """Every word with its time: [{'word', 'start', 'end', 'probability'}], and the language."""
    segments, info = model.transcribe(audio, language=language, task='transcribe', beam_size=5, word_timestamps=True,
                                      vad_filter=True, vad_parameters={'min_silence_duration_ms': 700},
                                      condition_on_previous_text=False, initial_prompt=TALK)
    words = []
    for segment in segments:
        for word in segment.words or []:
            if words and word.word.strip() and not word.word.startswith(' '):  # "o" + "'clock": one word in two parts.
                words[-1] = {**words[-1], 'word': words[-1]['word'] + word.word.strip(), 'end': float(word.end)}
            elif words and _echo(words[-1], word):
                continue
            elif word.word.strip():
                words.append({'word': word.word.strip(), 'start': float(word.start), 'end': float(word.end),
                              'probability': float(word.probability)})
    return words, str(info.language)


def _echo(before: dict, word) -> bool:
    """Whisper hears the word at the edge of its half-minute windows twice: the same word again with no time between, and
    it is not sure of it. A person's own "I, I" has its time and stays."""
    return bare(before['word']) == bare(word.word) != '' and word.start - before['end'] < 0.03 and word.probability < 0.6


def rests(audio: np.ndarray, rate: int = WHISPER_RATE, shortest: float = PAUSE) -> list[tuple[float, float]]:
    """The silences between the first and the last sound, (start, end) in seconds, over the room's own noise."""
    hop = rate // 100
    count = len(audio) // hop
    if count < 30:
        return []
    level = np.sqrt((audio[:count * hop].reshape(count, hop) ** 2).mean(axis=1))
    level = np.convolve(level, np.ones(3) / 3, 'same')
    loud, room = float(np.percentile(level, 95)), float(np.percentile(level, 8))
    quiet = level < min(0.25 * loud, max(0.05 * loud, 2.0 * room))
    sounds = np.flatnonzero(~quiet)
    found, start = [], None
    for index in range(sounds[0], sounds[-1] + 1) if len(sounds) else ():
        if quiet[index] and start is None:
            start = index
        elif not quiet[index] and start is not None:
            if (index - start) / 100 >= shortest:
                found.append((start / 100, index / 100))
            start = None
    return found


# ----- the words ------------------------------------------------------------------------------------------------

def bare(word: str) -> str:
    return re.sub(r"^[^\w']+|[^\w']+$", '', word).replace('’', "'").lower()


def without_sounds(words: list[dict]) -> list[dict]:
    """The words without "um" and "uh". A full stop on one goes to the word before, so no sentence runs into the next."""
    out: list[dict] = []
    for word in words:
        if bare(word['word']) not in SOUNDS:
            out.append(dict(word))
        elif out and re.search(r'[.!?]$', word['word']) and not re.search(r'[.!?]$', out[-1]['word']):
            out[-1]['word'] = out[-1]['word'].rstrip(',;:') + word['word'][-1]
    return out


def sentences(words: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = [[]]
    for word in words:
        out[-1].append(word)
        if re.search(r'[.!?…]["\'”’)]*$', word['word']):
            out.append([])
    return [sentence for sentence in out if sentence]


def as_text(words: list[dict]) -> str:
    text = ' '.join(_capital(' '.join(word['word'] for word in sentence)) for sentence in sentences(words))
    return re.sub(r'\s+([,.!?;:])', r'\1', text).strip()


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def choose(words: list[dict]) -> list[dict]:
    """The 200-300 words to keep: whole sentences in a row, the stretch Whisper heard most surely. Everything when the
    recording is that long itself."""
    if len(words) < LEAST:
        return []
    if len(words) <= MOST:
        return words
    parts, best = sentences(words), None
    for first in range(len(parts)):
        run: list[dict] = []
        for sentence in parts[first:]:
            if len(run) + len(sentence) > MOST:
                break
            run = run + sentence
        if len(run) >= LEAST:
            sure = statistics.fmean(word['probability'] for word in run)
            if best is None or sure > best[0] + 0.005:
                best = (sure, run)
    if best is None:  # Hardly a full stop in it: the first 300 words, as they came.
        return words[:MOST]
    return best[1]


def style(words: list[dict], silences: list[tuple[float, float]], spoken: float) -> dict:
    """How the person talks. words: all of the recording's. silences: rests. spoken: seconds from first to last sound."""
    said = [bare(word['word']) for word in words if bare(word['word'])]
    lengths = [len(sentence) for sentence in sentences(without_sounds(words))]
    joined, flat = Counter(word for word in said if word in JOINERS), f' {" ".join(said)} '
    contractions = Counter(word for word in said if CONTRACTION.match(word) and not NOUN_S.match(word))
    phrases = Counter({phrase: flat.count(f' {phrase} ') for phrase in FILLERS if f' {phrase} ' in flat})
    sounds = sum(word in SOUNDS for word in said)
    held = [end - start for start, end in silences]
    ends = [sentence[-1]['end'] for sentence in sentences(words)]
    at_end = sum(any(start - 0.35 <= end <= stop + 0.1 for end in ends) for start, stop in silences)
    per = 100 / max(1, len(said))
    quarter = statistics.quantiles(lengths, n=4) if len(lengths) > 1 else [lengths[0]] * 3 if lengths else [0, 0, 0]
    return {'words': len(said), 'seconds': round(spoken, 1),
            'sentence_words': {'usual': round(statistics.median(lengths), 1) if lengths else 0,
                               'middle_half': [round(quarter[0], 1), round(quarter[2], 1)],
                               'shortest': min(lengths, default=0), 'longest': max(lengths, default=0),
                               'spread': round(statistics.pstdev(lengths), 1) if lengths else 0,
                               'short_share': round(sum(n <= SHORT for n in lengths) / max(1, len(lengths)), 2),
                               'long_share': round(sum(n >= LONG for n in lengths) / max(1, len(lengths)), 2)},
            'joining_words': joined.most_common(6), 'joining_per_100': round(sum(joined.values()) * per, 1),
            'contractions': contractions.most_common(6), 'contractions_per_100': round(sum(contractions.values()) * per, 1),
            'habits': phrases.most_common(5), 'um_and_uh': sounds,
            'words_a_minute': round(len(said) * 60 / max(1.0, spoken)),
            'words_a_minute_without_pauses': round(len(said) * 60 / max(1.0, spoken - sum(held))),
            'pauses': {'count': len(held), 'a_minute': round(len(held) * 60 / max(1.0, spoken), 1),
                       'usual': round(statistics.median(held), 2) if held else 0, 'longest': round(max(held, default=0), 2),
                       'spread': round(statistics.pstdev(held), 2) if held else 0,
                       'over_a_second': sum(rest >= 1 for rest in held),
                       'inside_sentences': round(1 - at_end / len(held), 2) if held else 0}}


def report_lines(found: dict) -> list[str]:
    size, rest = found['sentence_words'], found['pauses']

    def listed(rows) -> str:
        return ', '.join(f'{word} ({count})' for word, count in rows) or 'none'
    return [
        'HOW YOU TALK (' + f'{found["words"]} words in {found["seconds"]:.0f} seconds)',
        f'  Sentences: usually {size["usual"]:g} words; half of them are {size["middle_half"][0]:g} to {size["middle_half"][1]:g}, '
        f'the shortest is {size["shortest"]}, the longest {size["longest"]}.',
        f'    Short ones ({SHORT} words or fewer): {size["short_share"]:.0%}. Long running ones ({LONG} or more): {size["long_share"]:.0%}.',
        f'  Joining words: {listed(found["joining_words"])}. That is {found["joining_per_100"]:g} in every 100 words.',
        f'  Contractions: {listed(found["contractions"])}. That is {found["contractions_per_100"]:g} in every 100 words.',
        f'  Habits: {listed(found["habits"])}; "um" and "uh": {found["um_and_uh"]}.',
        f'  Speed: {found["words_a_minute"]} words a minute, {found["words_a_minute_without_pauses"]} while you are speaking.',
        f'  Pauses: {rest["a_minute"]:g} a minute, usually {rest["usual"]:g} s, the longest {rest["longest"]:g} s; '
        f'{rest["over_a_second"]} of a second or more; {rest["inside_sentences"]:.0%} fall inside a sentence.',
        '  (The full stops are Whisper\'s guess, so read the sentence numbers as "about".)']


# ----- clips for later training ---------------------------------------------------------------------------------

def cut_plan(words: list[dict], silences: list[tuple[float, float]], total: float) -> list[dict]:
    """Where to cut a long recording: clips of CLIP_SHORTEST to CLIP_LONGEST seconds that begin and end in a silence,
    at a sentence's end when there is one. [{'start', 'end', 'text', 'sure'}] in seconds."""
    edges = []  # (word number a clip may end after, the middle of the silence there, a sentence ends there)
    for start, end in silences:
        middle = (start + end) / 2
        after = [at for at, word in enumerate(words) if (word['start'] + word['end']) / 2 < middle]
        if after and after[-1] + 1 < len(words) and end - start >= 0.18:
            edges.append((after[-1], middle, bool(re.search(r'[.!?…]["\'”’)]*$', words[after[-1]]['word']))))
    edges = [(-1, max(0.0, words[0]['start'] - 0.3), True), *edges, (len(words) - 1, min(total, words[-1]['end'] + 0.3), True)] if words else []
    out, at = [], 0
    while at < len(edges) - 1:
        begin = edges[at]
        fits = [place for place in range(at + 1, len(edges)) if CLIP_SHORTEST <= edges[place][1] - begin[1] <= CLIP_LONGEST]
        whole = [place for place in fits if edges[place][2]]
        if not fits:  # Too short to the next silence and too long to the one after: this stretch is left out.
            at += 1
            continue
        # A sentence's own end first, the nearest to a comfortable 7 seconds.
        place = min(whole or fits, key=lambda one: abs(edges[one][1] - begin[1] - 7.0))
        mine = words[begin[0] + 1:edges[place][0] + 1]
        if mine:
            out.append({'start': round(begin[1], 3), 'end': round(edges[place][1], 3),
                        'text': re.sub(r'\s+([,.!?;:])', r'\1', ' '.join(word['word'] for word in mine)),
                        'sure': round(statistics.fmean(word['probability'] for word in mine), 3)})
        at = place
    return out


def clip_problem(clip: np.ndarray, sure: float) -> str | None:
    """Why a clip is not clean enough to learn from, or None."""
    if sure < CLIP_SURE:
        return 'the words are not certain'
    if float(np.mean(np.abs(clip) >= 0.985)) > 0.0005:
        return 'too loud: the sound is clipped'
    hop = CLIP_RATE // 50
    count = len(clip) // hop
    level = np.sqrt((clip[:count * hop].reshape(count, hop) ** 2).mean(axis=1))
    loud, quiet = float(np.percentile(level, 90)), float(np.percentile(level, 5))
    if loud < 0.005:
        return 'too quiet'
    if loud / max(quiet, 1e-7) < 7:  # About 17 dB.
        return 'too much noise behind the voice'
    return None


def write_clips(path: Path, words: list[dict], audio: np.ndarray, folder: Path, agreed: str) -> dict:
    """The clean clips of one recording as 24 kHz mono WAVs with metadata.csv (file|words), the usual training layout."""
    from voice import fade_edges, write_wav  # noqa: PLC0415
    folder.mkdir(parents=True, exist_ok=True)
    (folder / '.gitignore').write_text('*\n', encoding='utf-8')  # Private, wherever this folder is copied to.
    (folder / 'PRIVATE.txt').write_text('Recordings of a real voice. Never publish, upload or share this folder.\n', encoding='utf-8')
    stem = re.sub(r'[^A-Za-z0-9]+', '_', path.stem).strip('_')[:40] or 'recording'
    silences = rests(np.interp(np.arange(0, len(audio), CLIP_RATE / WHISPER_RATE), np.arange(len(audio)), audio), shortest=0.18)
    # One gain for the whole recording: the loud and quiet moments of a talker stay as they were.
    gain = min(4.0, 0.89 / max(1e-6, float(np.percentile(np.abs(audio), 99.99))))
    rows, dropped = [], Counter()
    for old in folder.glob(f'{stem}_[0-9][0-9][0-9][0-9].wav'):  # The same recording cut again replaces itself.
        old.unlink()
    for clip in cut_plan(words, silences, len(audio) / CLIP_RATE):
        piece = audio[round(clip['start'] * CLIP_RATE):round(clip['end'] * CLIP_RATE)]
        problem = clip_problem(piece, clip['sure'])
        if problem:
            dropped[problem] += 1
            continue
        name = f'{stem}_{len(rows) + 1:04d}.wav'
        write_wav(folder / name, fade_edges(piece * gain), CLIP_RATE)
        rows.append({'file': name, **clip})
    table = folder / 'metadata.csv'
    kept = [line for line in (table.read_text(encoding='utf-8').splitlines() if table.is_file() else [])
            if not re.match(re.escape(stem) + r'_\d{4}\.wav\|', line)]
    table.write_text('\n'.join(kept + [f'{row["file"]}|{row["text"].replace("|", " ")}' for row in rows]) + '\n', encoding='utf-8')
    (folder / f'{stem}.json').write_text(json.dumps({'recording': path.name, 'agreed': agreed, 'clips': rows,
                                                     'left_out': dict(dropped)}, indent=1, ensure_ascii=False), encoding='utf-8')
    return {'clips': len(rows), 'seconds': round(sum(row['end'] - row['start'] for row in rows), 1), 'left_out': dict(dropped)}


# ----- the command ----------------------------------------------------------------------------------------------

WHERE_IT_GOES = ('The recording stays on this PC. The 200-300 words that are saved will be sent to Claude each time a story is written, as an example of '
                 'how you talk. Clips (--clips) are only kept here, for training later.')


def ask_consent(ask=input) -> str:
    """The person's yes, with its date. Anything else stops the script before a recording is opened."""
    print('Whose voice is in this recording? Go on only if it is YOUR voice, or the speaker has clearly agreed to this use.')
    print(WHERE_IT_GOES)
    try:
        answer = ask('Is it yours, or has the speaker agreed? Type yes or no: ').strip().lower()
    except EOFError:
        answer = ''
    if answer not in ('yes', 'y'):
        raise SampleError('Stopped. Nothing was read and nothing was saved.')
    return f'The person at this computer confirmed on {datetime.now():%Y-%m-%d %H:%M} that the voice is theirs or its speaker agreed.'


def make_sample(paths: list[Path], hear, target: Path = SAMPLE_FILE, keep_fillers: bool = False) -> dict:
    """hear(audio) -> (words, language). Several recordings are put one after another."""
    words, silences, spoken = [], [], 0.0
    for path in paths:
        audio = read_audio(path)
        mine, language = hear(audio)
        if not mine:
            raise SampleError(f'No speech was found in {path.name}.')
        if language != 'en':
            raise SampleError(f'{path.name} sounds like the language "{language}", and the scripts are in English. '
                              'If it is English, run it again with --language en.')
        gaps = rests(audio)
        # Later recordings carry on after the earlier ones, with no pause counted between them.
        shift = spoken - mine[0]['start']
        words += [{**word, 'start': word['start'] + shift, 'end': word['end'] + shift} for word in mine]
        silences += [(start + shift, end + shift) for start, end in gaps if mine[0]['start'] < start and end < mine[-1]['end'] + 0.1]
        spoken += mine[-1]['end'] - mine[0]['start']
    found = style(words, silences, spoken)
    kept = choose(words if keep_fillers else without_sounds(words))
    if not kept:
        raise SampleError(f'Only {found["words"]} words were heard, and the sample needs {LEAST}. Record about '
                          f'{max(20, round((LEAST + 30 - found["words"]) / max(1, found["words_a_minute"]) * 60, -1)):.0f} seconds more '
                          'and give both files in one command. Nothing was saved.')
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():  # The one before stays, in case it was better.
        os.replace(target, target.with_name(target.stem + '.previous.txt'))
    target.write_text(as_text(kept) + '\n', encoding='utf-8')
    return {'style': found, 'saved_words': len(kept), 'file': str(target), 'text': as_text(kept)}


def main(argv=None, *, ask=input, model=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='replace')
    parser = argparse.ArgumentParser(description='Turn a recording of you talking into the voice sample, on this computer only.')
    parser.add_argument('recordings', nargs='+', type=Path, help='m4a, mp3, wav or ogg; several are put together')
    parser.add_argument('--clips', action='store_true', help='cut long recordings into clips with their words, for later training')
    parser.add_argument('--keep-fillers', action='store_true', help='keep "um" and "uh" in the sample')
    parser.add_argument('--language', help='en, when an English recording is taken for something else')
    parser.add_argument('--gpu', action='store_true', help='use the graphics card (faster; not while a video is being made)')
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR, help=argparse.SUPPRESS)
    parser.add_argument('--out', type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    try:
        agreed = ask_consent(ask)
        for path in options.recordings:
            read_audio(path)  # A wrong name is said now, not after the model has loaded.
        print('Loading the speech model from this computer. Nothing is sent anywhere. This can take a few minutes...', flush=True)
        model = model or load_model(options.model_dir, options.gpu)

        def hear(audio):
            return transcribe(model, audio, options.language)
        if options.clips:
            folder = Path(options.out or CLIPS_DIR)
            for path in options.recordings:
                words, _ = hear(read_audio(path))
                if not words:
                    raise SampleError(f'No speech was found in {path.name}.')
                made = write_clips(path, words, read_audio(path, CLIP_RATE), folder, agreed)
                left = '; '.join(f'{count} left out ({why})' for why, count in made['left_out'].items())
                print(f'{path.name}: {made["clips"]} clips, {made["seconds"] / 60:.1f} minutes' + (f'; {left}' if left else '') + '.')
            print(f'Saved in {folder}. The words of every clip are in metadata.csv. Keep this folder private.')
            return 0
        made = make_sample(options.recordings, hear, options.out or SAMPLE_FILE, options.keep_fillers)
        print('\n' + '\n'.join(report_lines(made['style'])))
        print(f'\nSAVED: {made["saved_words"]} words in {made["file"]}\n\n{made["text"]}\n\n{WHERE_IT_GOES}\n')
        print('Read it once. If a word is wrong, or something private is in it, open the file in Notepad and change it.')
        return 0
    except SampleError as exc:
        print(str(exc))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
