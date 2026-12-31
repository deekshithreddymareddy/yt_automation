"""The edit style of a video, resolved for its genre from edit_style.json (EDIT_HOOKS.md H0).

load(genre_key) gives one dict of rules: the defaults, then the parent's (fear or explainer), then the genre's.
get(style, 'long.pace.opening.first_shot_max_s', 4.0) reads one value and is safe with style=None, so a caller can
always write get(style, path, today's value) and behaves exactly as today when there is no style.
"""
from __future__ import annotations

import functools
import json
import logging
from pathlib import Path

STYLE_FILE = Path(__file__).resolve().parent / 'edit_style.json'
log = logging.getLogger(__name__)


def _strip(node):
    """The node without the notes for people (keys that start with '_')."""
    if isinstance(node, dict):
        return {key: _strip(value) for key, value in node.items() if not str(key).startswith('_')}
    return node


def _merge(base, over):
    """Dicts merge key by key; anything else (lists, numbers, text) is replaced."""
    if isinstance(base, dict) and isinstance(over, dict):
        merged = dict(base)
        for key, value in over.items():
            merged[key] = _merge(base[key], value) if key in base else value
        return merged
    return over


@functools.lru_cache(maxsize=4)
def _read(path: str, changed: float) -> str:
    return Path(path).read_text(encoding='utf-8')


def load(genre_key: str, path: Path | str = STYLE_FILE) -> dict:
    """The resolved style for one genre key of youtuber/genres.json. 'fear' and 'explainer' give the parent's own
    rules; an unknown key gives the explainer's. The result is the caller's own copy. Raises when the file is missing
    or broken: load_or_none is the one that never does."""
    path = Path(path)
    data = json.loads(_read(str(path), path.stat().st_mtime))
    key = str(genre_key or 'explainer')
    genre = data['genres'].get(key) or {'parent': key if key in data['parents'] else 'explainer'}
    if key in data['parents'] and key not in data['genres']:
        genre = {'parent': key}
    style = _merge(data['defaults'], data['parents'].get(genre['parent'], {}))
    style = _merge(style, {name: value for name, value in genre.items() if name != 'parent'})
    return {**_strip(style), 'genre': key, 'parent': genre['parent'], 'version': data['version'],
            'checks': data.get('checks', [])}


def load_or_none(genre_key: str, path: Path | str = STYLE_FILE) -> tuple[dict | None, str]:
    """(style, note). A missing or broken file gives (None, one line for run['notes']) and never stops a video."""
    try:
        return load(genre_key, path), ''
    except Exception as exc:  # noqa: BLE001 - the video is then edited as before
        log.warning('The edit style could not be read', exc_info=True)
        return None, f'The edit style could not be read ({type(exc).__name__}): this video is edited the old way.'


def get(style: dict | None, dotted: str, default=None):
    """style['long']['pace'] as get(style, 'long.pace'); default when a part is missing or style is None."""
    node = style
    for part in dotted.split('.'):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
