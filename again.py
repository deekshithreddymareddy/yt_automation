"""A finished long video made once more with better pictures, for free.

The photo sites (Wikimedia, Openverse, Pixabay, the Library of Congress) refuse downloads for hours when they have had enough.
A video made on such a day is full of painted pictures and falls under the 70% rule, although its real photos exist. Its script
is paid for and its voice is recorded, so nothing of that is made twice: keep() puts both beside the finished video, and
AutopilotService.photos_again makes a second video from them in which only the pictures, the edit and the music are new.

The first video stays as it is. Claude is not asked: NoClaude stands where the engine would, and every question to it fails."""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from storyvoice import LABEL as STORY_LABEL
from voice import time_words

log = logging.getLogger('again')
FOLDER = 'again'
SCRIPT, KEPT = 'script.json', 'kept.json'


class CannotAgain(RuntimeError):
    """The message is shown on the page."""


class NoClaude:
    """The engine of a video that is made again: there is nothing left to write, so nothing may be asked (or paid)."""

    def ask_json(self, *args, **options):
        raise CannotAgain('This video is made again from its finished script: Claude is not asked for it.')


class KeptVoice:
    """The voice of a video that is made again: its recordings, chapter by chapter. Nothing is loaded or spoken."""
    name, device, notes = 'kept', 'cpu', ()

    def __init__(self, label: str = ''):
        self.label = label or 'the voice of the first version'

    def prepare(self) -> None:
        pass

    def close(self) -> None:
        pass


def script_text(parts: dict, run: dict, keys) -> str:
    """The finished script as it is before the video is made (the making writes its results into the same rows)."""
    try:
        return json.dumps({'parts': parts, 'run': {key: run[key] for key in keys if key in run}}, ensure_ascii=False)
    except (TypeError, ValueError):
        log.warning('The script could not be kept for a second version', exc_info=True)
        return ''


def keep(folder: Path, text: str, work: Path, narrations: list[dict], label: str) -> bool:
    """Put the script and every chapter's voice beside a finished video. Whole or not at all; never raises."""
    box, part = Path(folder) / FOLDER, Path(folder) / f'{FOLDER}.part'
    if not text or not narrations:
        return False
    try:
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        for number, narration in enumerate(narrations, 1):
            shutil.copyfile(Path(work) / f'voice{number}.wav', part / f'voice{number}.wav')
            (part / f'voice{number}.json').write_text(json.dumps(narration, ensure_ascii=False, default=float), encoding='utf-8')
        (part / SCRIPT).write_text(text, encoding='utf-8')
        (part / KEPT).write_text(json.dumps({'chapters': len(narrations), 'voice': label}, ensure_ascii=False), encoding='utf-8')
        shutil.rmtree(box, ignore_errors=True)
        part.replace(box)
        return True
    except (OSError, ValueError, TypeError):
        log.warning('The script and the voice of %s could not be kept for a second version', folder, exc_info=True)
        shutil.rmtree(part, ignore_errors=True)
        return False


def _kept(folder: Path) -> dict | None:
    """The small record of a kept video, when all its files are there."""
    box = Path(folder) / FOLDER
    try:
        kept = json.loads((box / KEPT).read_text(encoding='utf-8'))
        count = int(kept['chapters'])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    whole = count > 0 and (box / SCRIPT).is_file() and all(
        (box / f'voice{number}.{kind}').is_file() for number in range(1, count + 1) for kind in ('wav', 'json'))
    return kept if whole else None


def possible(folder: Path) -> bool:
    """Whether this finished video has everything a second version needs. Cheap: the page asks every few seconds."""
    return _kept(folder) is not None


def load(folder: Path) -> dict:
    """{'parts', 'run', 'chapters', 'voice'} of a kept video."""
    kept = _kept(folder)
    try:
        if kept is None:
            raise ValueError
        return {**json.loads((Path(folder) / FOLDER / SCRIPT).read_text(encoding='utf-8')), **kept}
    except (OSError, ValueError):
        raise CannotAgain('The script and the voice of this video are not on this PC any more, so it cannot be made again '
                          'for free.') from None


def heard(narration: dict) -> dict:
    """Recordings kept before 29 December 2026 do not say that the story voice's words have the times they were heard at. They have, wherever
    a line's words are not simply its length shared out."""
    words = narration.get('words') or []
    if narration.get('voice_label') != STORY_LABEL or any('exact' in word for word in words):
        return narration
    lines, out = {row['index']: row for row in narration.get('lines') or []}, []
    for index in dict.fromkeys(word.get('line') for word in words):
        mine, row = [word for word in words if word.get('line') == index], lines.get(index)
        shared = time_words(' '.join(str(word['word']) for word in mine), float(row['start']), float(row['end'])) if row else []
        true = len(shared) == len(mine) and max((abs(one['start'] - two['start']) for one, two in zip(shared, mine)), default=0.0) > 0.03
        out += [{**word, 'exact': True} for word in mine] if true else mine
    return {**narration, 'words': out}


def narration(folder: Path, number: int, path: Path) -> dict:
    """Chapter number's voice as voice.narrate gave it: the sound at path, the times of its lines and words returned."""
    box = Path(folder) / FOLDER
    try:
        shutil.copyfile(box / f'voice{number}.wav', path)
        return heard({**json.loads((box / f'voice{number}.json').read_text(encoding='utf-8')), 'file': str(path)})
    except (OSError, ValueError):
        raise CannotAgain(f'The voice of chapter {number} could not be read, so the video cannot be made again.') from None
