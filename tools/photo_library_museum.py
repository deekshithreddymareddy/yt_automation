"""Real rooms of a country and a time, for the photo library: the interiors its open-air museums keep.

    .venv/Scripts/python.exe -X utf8 tools/photo_library_museum.py get "Arnol Blackhouse=inside|fire|bedroom" "Skye Museum of Island Life, interiors=."
    .venv/Scripts/python.exe -X utf8 tools/photo_library_museum.py sheet            (numbered sheets of what waits: assets/photo_library/pending)
    .venv/Scripts/python.exe -X utf8 tools/photo_library_museum.py take choice.json ({"3": ["bedroom", "box bed"], "5": "a mannequin in it"})

    ... get "search:intitle:HABS intitle:kitchen intitle:interior=fireplace|stove@8"      (a search instead of a category, at most 8 photos)

get: each argument is a Wikimedia Commons category and a pattern for the titles to take; licence and size are checked, the photos
wait in assets/photo_library/pending and no video can use them. take: a list says what a photo shows and lets videos use it, a
text says why it is never used (both are kept in assets/photo_library/review.json).

"only:Flannan" among the words keeps a photo for the stories with that name in their topic: the house of one story's people.

"in:Britain" or "in:America" keeps a room or a house for the stories of that country (archive.at_home); leave it out only for a
thing that looks the same everywhere (a lens, a rope, an iron range). Use no word with a second meaning: "cell block" stood under
"a block of stone", and "roof beams" under the beam of a lighthouse.

America's rooms are in the Historic American Buildings Survey (HABS in the title): kitchens, jail cells, cellars, farmhouses,
photographed without people since 1933, in the public domain.

Why by eye: the automatic picture check, which must stay as strict as it is for photos nobody looked at, takes a pot hanging from a
beam for "a hanged person" and a box bed for "a coffin" and blocked nearly every room of the Arnol blackhouse; and it lets a
plastic clock pass for an old one. Never take a photo with a person or a mannequin in it, a modern thing, or a wound or a body.
"""
from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import archive  # noqa: E402

SHELF = ROOT / 'assets' / 'photo_library'
PENDING, REVIEW = SHELF / 'pending', SHELF / 'review.json'


def review() -> dict:
    try:
        seen = json.loads(REVIEW.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        seen = {}
    return {'good': dict(seen.get('good') or {}), 'wrong': dict(seen.get('wrong') or {})}


def waiting() -> list[Path]:
    return sorted(PENDING.glob('*.json'), key=lambda side: json.loads(side.read_text(encoding='utf-8'))['order'])


def get(arguments: list[str]) -> int:
    folder = ROOT / 'outputs' / 'archive_cache'
    http = archive.Polite(answers=folder / 'answers', memory=folder / 'hosts.json')
    commons = archive.CommonsSource(http, 1280)
    finder = archive.ArchiveFinder(cache_dir=PENDING, matcher=None, http=http, sources=[commons])
    finder.downloads_left, began, known = 1000, time.time(), review()
    order = max([json.loads(side.read_text(encoding='utf-8'))['order'] for side in PENDING.glob('*.json')], default=0)
    for argument in arguments:
        name, _, pattern = argument.partition('=')
        pattern, _, most = pattern.partition('@')
        rows = commons.search(name[7:], 50) if name.startswith('search:') else commons.tree(name, limit=200, pages=4)[0]
        kept = tried = 0
        for candidate in rows:
            if most and kept >= int(most):
                break
            title = archive.clean_title(candidate.title)
            candidate.extra.update(tier='stock', kind='photo', museum=name)
            if (not re.search(pattern or '.', title, re.I) or not archive.gate(candidate)[0] or archive.resolution_score(candidate)[1]
                    or candidate.page_url in known['good'] or candidate.page_url in known['wrong'] or finder.cache.paths(candidate.key)[1].is_file()):
                continue
            tried += 1
            loaded = finder._download(candidate)
            if {'thumb.wikimedia.org', 'upload.wikimedia.org', 'commons.wikimedia.org'} & set(http.blocked):
                print('stopped: Wikimedia asked us to wait', flush=True)
                return 1
            if loaded is None or loaded[0] is None or min(loaded[0].size) < archive.STOCK_SIDE:
                continue
            order, kept = order + 1, kept + 1
            finder.cache.save(candidate.key, loaded[0], {'order': order, 'stock': {**asdict(candidate), 'extra': dict(candidate.extra)}})
        print(f'{time.time() - began:5.0f}s {name}: kept {kept} of {tried}, {len(rows)} there', flush=True)
    return 0


def sheet() -> int:
    import cv2
    import numpy as np
    tiles = []
    for side in waiting():
        data, picture = json.loads(side.read_text(encoding='utf-8')), cv2.imread(str(side.with_suffix('.jpg')))
        scale = min(380 / picture.shape[1], 270 / picture.shape[0])
        picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tile = np.zeros((290, 380, 3), np.uint8)
        tile[20:20 + picture.shape[0], :picture.shape[1]] = picture
        cv2.putText(tile, f"{data['order']} {archive.clean_title(data['stock']['title'])[-44:]}".encode('ascii', 'replace').decode(), (2, 14), 0, .38, (0, 255, 255), 1)
        tiles.append(tile)
    for number in range(0, len(tiles), 20):
        part = tiles[number:number + 20]
        part += [np.zeros((290, 380, 3), np.uint8)] * (-len(part) % 5)
        cv2.imwrite(str(SHELF / f'pending_{number // 20}.jpg'), np.vstack([np.hstack(part[at:at + 5]) for at in range(0, len(part), 5)]), [1, 86])
    print(len(tiles), 'waiting')
    return 0


def take(path: str) -> int:
    choice, seen, cache = json.loads(Path(path).read_text(encoding='utf-8')), review(), archive.Cache(ROOT / 'outputs' / 'archive_cache')
    from PIL import Image
    for side in waiting():
        data = json.loads(side.read_text(encoding='utf-8'))
        said = choice.get(str(data['order']))
        if said is None:
            continue
        candidate, image = archive.Candidate(**data['stock']), side.with_suffix('.jpg')
        if isinstance(said, list):
            seen['good'][candidate.page_url] = said
            with Image.open(image) as opened:
                picture = opened.convert('RGB')
            if 'HABS' in candidate.title or 'HAER' in candidate.title:   # The survey's negatives: a film edge with its number written on it.
                wide, high = picture.size
                picture = picture.crop((int(0.075 * wide), int(0.075 * high), int(0.925 * wide), int(0.925 * high)))
            cache.save(candidate.key, picture, {
                'blocked': False, 'licence': archive.licence_record(candidate), 'hash': archive.dhash(picture), 'grayscale': archive.is_grayscale(picture),
                'safety': {'safe': True, 'person': False, 'label': '', 'rule': 'looked at by eye', 'version': archive.SAFETY_VERSION},
                'title': candidate.title, 'size': list(picture.size), 'source': candidate.source, 'kind': 'photo', 'year': candidate.year,
                'categories': candidate.categories[:40], 'stock': data['stock']})
        else:
            seen['wrong'][candidate.page_url] = str(said)
        side.unlink()
        image.unlink()
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    REVIEW.write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding='utf-8')
    print(len(seen['good']), 'good,', len(seen['wrong']), 'wrong,', len(waiting()), 'waiting')
    return 0


if __name__ == '__main__':
    sys.exit(get(sys.argv[2:]) if sys.argv[1:2] == ['get'] else take(sys.argv[2]) if sys.argv[1:2] == ['take'] else sheet())
