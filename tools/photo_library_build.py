"""Fills the app's shelf of real photos of old things: a bed, a clock, a kitchen range, a rope, a corridor.

    .venv/Scripts/python.exe -X utf8 tools/photo_library_build.py [--each 4] [--only "wall clock,iron bed"]

A story is told in rooms no archive photographed. For each thing in THINGS it asks Wikimedia Commons once for files with the
thing in their title, takes the free ones that are large enough (archive.gate, the same licence rules as for a video), downloads
a few at the polite pace, looks at each (the safety check, nobody in it, and it must look like the thing) and keeps it in
outputs/archive_cache with its maker, licence and page. Every later video may use it (ArchiveFinder._shelf) and credits it.
It can be stopped at any time and goes on where it was. It stops for the day when the site refuses.
No photo is used before somebody looked at it: write its page address into assets/photo_library/review.json, under "good"
({address: [what it shows]}) or "wrong" ({address: why}). "Old Wall Clock" was a plastic quartz clock and "Combination kitchen range" a drawing.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import archive  # noqa: E402
import fit  # noqa: E402

DONE = ROOT / 'assets' / 'photo_library' / 'done.json'
LOOKS_LIKE = -3.0
RIVALS = ('a new modern {}', 'a drawing or diagram of a {}', 'a {} cut out on a plain white background', 'a printed page with text')
NEW = re.compile(r'\b(?:new|modern|quartz|replica|plastic|digital|led|logo|icon|diagram|drawing|plan|patent|model|toy|lego|museum shop|catalogue|fig)\b', re.I)
# thing: other words a script may use for it
THINGS = {
    'iron bed': 'old bed,empty bed,bedstead', 'box bed': 'bunk,bunk bed', 'old bedroom': 'bedroom', 'cradle': 'cot',
    'kitchen range': 'iron grate,stove,old kitchen,range', 'old kitchen': 'kitchen', 'copper pots': 'pots,pans', 'kettle': '',
    'kitchen table': 'wooden table,table', 'fireplace': 'stone fireplace,hearth', 'hearth': 'cold hearth,ashes', 'candlestick': 'candle',
    'oil lamp': 'paraffin lamp,lamp', 'hurricane lantern': 'lantern,storm lantern', 'gas lamp': 'street lamp', 'wall clock': 'clock',
    'mantel clock': 'clock', 'grandfather clock': 'longcase clock', 'pocket watch': 'watch', 'corridor': 'dark corridor,hallway,narrow corridor',
    'staircase': 'old staircase,stairs', 'spiral staircase': 'winding stair', 'attic': '', 'cellar': 'basement', 'wooden door': 'closed door,old door',
    'door lock': 'lock,keyhole', 'old key': 'key,iron key', 'iron gate': 'gate,closed gate', 'broken window': 'window', 'wooden chair': 'chair,empty chair',
    'rocking chair': 'chair', 'writing desk': 'desk,office desk', 'old mirror': 'mirror', 'old piano': 'piano', 'sewing machine': '', 'old doll': 'doll',
    'handwritten letter': 'letter,handwriting', 'inkwell': 'ink,pen', 'dip pen': 'pen,nib', 'typewriter': '', 'ledger': 'logbook,account book',
    'old diary': 'diary,notebook', 'telegram': '', 'old telephone': 'telephone', 'school slate': 'slate', 'overcoat': 'old coat,coat', 'oilskin': 'waterproof coat',
    'leather boots': 'sea boots,boots,old boots', 'old suitcase': 'suitcase,trunk', 'spectacles': 'glasses', 'rope coil': 'old rope,rope,coil', 'lifebuoy': 'life ring',
    'anchor': '', 'rowing boat': 'open boat,wooden boat', 'fishing boat': '', 'ship wheel': 'helm', 'ship bell': 'bell', 'barometer': '', 'telescope': '',
    'compass': "ship's compass", 'pier': 'jetty,quay', 'harbour': '', 'fresnel lens': 'lighthouse lens,lens', 'lighthouse stairs': 'spiral stair', 'foghorn': '',
    'steamship 1900': 'old steamship,steamship,steamer', 'steam yacht': 'small steamship,steamer', 'handcuffs': '', 'prison cell': 'cell', 'cell door': 'cell',
    'courtroom': 'court', 'hospital ward': 'old hospital,ward', 'medicine bottle': 'bottle', 'microscope': '', 'steam locomotive': 'steam train,train',
    'railway carriage interior': 'train compartment', 'railway tunnel': 'tunnel', 'horse carriage': 'carriage', 'abandoned house': 'empty house', 'farmhouse': '',
    'old barn': 'barn', 'water well': 'well', 'mine entrance': 'mine', 'castle ruin': 'ruin', 'ruined church': 'church ruin', 'foggy forest': 'forest', 'bare tree': 'tree',
    'frozen lake': 'ice', 'moorland': 'moor', 'tea cup': 'cup', 'old book': 'book', 'old camera': 'camera', 'radio 1940': 'old radio,radio', 'kerosene lamp': 'oil lamp',
}


def main() -> int:
    ask = argparse.ArgumentParser()
    ask.add_argument('--each', type=int, default=4)
    ask.add_argument('--only', default='')
    ask.add_argument('--stop', action='store_true')
    ask.add_argument('--files', default='', help='a json file: {"File:Name.jpg": ["thing", "other word for it"]}, photos somebody chose by eye')
    options = ask.parse_args()
    DONE.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(DONE.read_text(encoding='utf-8')) if DONE.is_file() else {}
    folder = ROOT / 'outputs' / 'archive_cache'
    http = archive.Polite(answers=folder / 'answers', memory=folder / 'hosts.json')
    commons = archive.CommonsSource(http, 1280)
    finder = archive.ArchiveFinder(cache_dir=folder, matcher=fit.Matcher(device='cpu'), http=http, sources=[commons])
    finder.downloads_left = 10_000
    only = [name.strip() for name in options.only.split(',') if name.strip()]
    began, kept = time.time(), 0
    if options.files:   # Chosen by eye: the same licence, safety and size gates as every other photo, then into the review as good.
        chosen = json.loads(Path(options.files).read_text(encoding='utf-8'))
        review = json.loads(archive.SHELF_REVIEW.read_text(encoding='utf-8'))
        for candidate in commons.files(titles=list(chosen)):
            things = next((words for title, words in chosen.items() if archive.plain(archive.clean_title(title)) == archive.plain(archive.clean_title(candidate.title))), None)
            if not things:
                continue
            candidate.extra.update(tier='stock', kind='photo', things=things)
            fits, why = archive.gate(candidate)[:2]
            got = finder.check(candidate) if fits else None
            if not got or got['safety'].get('person'):
                print('no :', archive.clean_title(candidate.title)[:60], '|', why or finder._refused.get(candidate.key) or finder.why.get(candidate.key) or 'a person in it', flush=True)
                if got:
                    finder.cache.update(candidate.key, stock=None)
                continue
            review['good'][candidate.page_url] = things
            kept += 1
            print('yes:', archive.clean_title(candidate.title)[:60], got['picture'].size, things, flush=True)
        archive.SHELF_REVIEW.write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding='utf-8')
        print('done,', kept, 'photos', flush=True)
        return 0
    for thing in [*only, *[name for name in THINGS if name not in only]]:   # --only: these first; add --stop to stop after them.
        if thing in done or options.stop and thing not in only:
            continue
        try:
            rows = commons.search(f'intitle:"{thing}"', limit=40)
        except (archive.RateLimited, archive.Budget) as exc:
            print('stopped:', exc, flush=True)
            if 'busy' in str(exc):   # The search server, not the site: the next thing after a rest.
                time.sleep(60)
                continue
            return 1
        except OSError as exc:
            print(thing, '-', exc, flush=True)
            continue
        good = []
        for candidate in rows:
            candidate.extra.update(tier='stock', kind='photo', things=[thing, *[word for word in THINGS.get(thing, '').split(',') if word]])
            if archive.kind_of(candidate) != 'photo' or not archive.gate(candidate)[0] or archive.resolution_score(candidate)[1]:
                continue
            if NEW.search(archive.plain(candidate.title)):
                continue
            if archive.STOCK_PEOPLE.search(archive.plain(candidate.title)) or archive.ANIMALS.search(archive.plain(candidate.title)):
                continue
            wide = candidate.width >= candidate.height
            good.append((not wide, len(archive.clean_title(candidate.title)), candidate))
        good.sort(key=lambda row: row[:2])   # Lying pictures with a short, plain title first ("Iron bed", not a lecture).
        names, tries = [], 0
        for *_, candidate in good:
            if len(names) >= options.each or tries >= 2 * options.each:
                break
            tries += 1
            got = finder.check(candidate)
            if 'upload.wikimedia.org' in http.blocked:
                print('stopped: Wikimedia asked us to wait', flush=True)
                return 1
            if not got or got['safety'].get('person'):
                if got:
                    finder.cache.update(candidate.key, stock=None)
                continue
            asked = [f'a photo of a {thing}', f'a photo of an old antique {thing}', *[rival.format(thing) for rival in RIVALS]]
            look = [float(value) for value in finder.matcher.logits([got['picture']], asked)[0]]
            if max(look[:2]) < LOOKS_LIKE or look[1] < max(look[2:]):
                finder.cache.update(candidate.key, stock=None)
                continue
            names.append(archive.clean_title(candidate.title))
        kept += len(names)
        done[thing] = names
        DONE.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'{time.time() - began:5.0f}s {thing}: {len(names)} of {len(rows)} | {"; ".join(names)[:140]}', flush=True)
    print('done,', kept, 'photos', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
