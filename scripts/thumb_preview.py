"""See every thumbnail the designer would draw for a video, on one sheet. A manual check: judge the pictures by eye.

    .venv\\Scripts\\python.exe scripts\\thumb_preview.py OUT [--work FOLDER] [--plan FILE | --run FOLDER]
                                                           [--paint PICTURE ... | --models] [--footage CLIP ...]

OUT gets thumb1.jpg to thumb3.jpg (what Autopilot would save), sheet.jpg (every candidate with its score, or
the reason it was turned down, and how it looks at 168x94 on a dark and on a light page) and small.jpg (the
chosen ones at phone sizes on YouTube's dark and light pages).

--work     a folder of chapter pictures named picture{chapter}-{n}.png, as a presenter video leaves them
--plan     a JSON file {"plan": {...}, "chapters": [...], "starts": [...]}; a built-in sample when left out
--run      a finished Autopilot run's folder (outputs/autopilot/ID): its plan, its spoken lines (shots1.json)
           and its chapter starts, to make its thumbnails again (no Claude, no video)
--paint    existing pictures, handed out in turn in place of the painter (nothing is painted)
--models   the real painter (imagegen.Painter, on the graphics card) and clip checker (fit.Matcher, on the
           processor, so the card holds one model), with Autopilot's time budget for painting
--footage  video clips: with them the footage look is previewed instead of the presenter look

Without --models nothing here loads a model, and nothing uses the internet: the pictures are then ranked and
scored by measurement alone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import thumbs  # noqa: E402

DARK, LIGHT = (15, 15, 15), (255, 255, 255)  # YouTube's dark and light pages.
SAMPLE = {
    'plan': {
        'title': 'Why your credit card balance never goes down', 'thumbnail_text': 'Stop paying this', 'mood': 'dramatic',
        'chapters': [{'title': f'Chapter {number}', 'beats': []} for number in range(1, 8)],
        'thumbnail_ideas': [
            {'style': 'face', 'text': 'STOP PAYING THIS', 'highlight': 'STOP', 'chapter': 2,
             'payoff': 'The one line on the statement that keeps the balance from falling.',
             'scene': 'a worried man at a kitchen table at night holding a paper bill, side light, dark background'},
            {'style': 'number', 'text': '$4,400 IN INTEREST', 'highlight': '$4,400', 'chapter': 3,
             'payoff': 'What a $5,000 balance costs when only the minimum is paid.',
             'scene': 'a tall stack of gold coins on a dark wooden table, hard side light, dark background'},
            {'style': 'object', 'text': 'THE BOX THEY HIDE', 'highlight': 'BOX', 'chapter': 5,
             'payoff': 'The small box on every statement that shows the real payoff time.',
             'scene': 'a single white envelope lying on a dark desk under one hard light, empty dark space on the left'}]},
    'chapters': [{'segments': [{'lines': [line]}]} for line in (
        'Your balance is not going down, and it is not your fault.',
        'You can stop paying this charge once you know where it sits on the statement.',
        'Paying only the minimum on five thousand dollars costs about four thousand four hundred dollars in interest.',
        'So the bank is in no hurry.',
        'There is a small box on every statement that most people never read, and the lender would rather you did not.',
        'Here is how to use it.', 'What would you pay off first?')],
    'starts': [0.0, 115.0, 205.0, 300.0, 372.0, 470.0, 560.0]}


class Handout:
    """Stands in for the painter: gives out existing pictures in turn and prints what it was asked to paint."""

    def __init__(self, files: list[str]):
        self.files, self.given = files, 0

    def paint(self, prompts, **_):
        pictures = []
        for prompt in prompts:
            print(f'  asked to paint: {prompt[:90]}')
            pictures.append(Image.open(self.files[self.given % len(self.files)]).convert('RGB'))
            self.given += 1
        return pictures


def from_run(folder: Path) -> dict:
    """{plan, chapters, starts} of a finished long video, as Autopilot passed them to the thumbnail designer:
    the plan's fields from run.json, each chapter's spoken lines from shots1.json."""
    video = json.loads((folder / 'run.json').read_text(encoding='utf-8'))['shorts'][0]
    shots = json.loads((folder / 'shots1.json').read_text(encoding='utf-8'))
    plan = {key: video.get(key) for key in ('title', 'keyword', 'thumbnail_text', 'promise', 'mood', 'topic', 'why_now',
                                            'hook_line', 'open_loops', 'best_chapter', 'thumbnail_ideas')}
    plan['description'] = (video.get('seo') or {}).get('description', '')
    plan['chapters'] = [{'title': chapter.get('title', ''), 'beats': []} for chapter in video.get('chapters') or []]
    chapters = [{'segments': [{'lines': [part['say'] for part in chapter['parts']]}]} for chapter in shots]
    return {'plan': plan, 'chapters': chapters, 'starts': [chapter['start'] for chapter in video.get('chapters') or []]}


def label_font(size: int = 20):
    try:
        return ImageFont.load_default(size)
    except TypeError:  # An older Pillow has one size only.
        return ImageFont.load_default()


def contact_sheet(made: list, chosen: list) -> Image.Image:
    """Every candidate as a tile: the picture, how it looks at 168x94 on both pages, and its score or its reasons."""
    wide, tall, strip = 640, 360, 170
    columns = 3
    rows = max(1, -(-len(made) // columns))
    sheet = Image.new('RGB', (columns * wide, rows * (tall + strip)), (32, 32, 36))
    pen, words = ImageDraw.Draw(sheet), label_font()
    for index, c in enumerate(sorted(made, key=lambda c: (not c.checks['passed'], -c.score))):
        x, y = (index % columns) * wide, (index // columns) * (tall + strip)
        sheet.paste(c.image.resize((wide, tall), Image.Resampling.LANCZOS), (x, y))
        small = c.image.resize((168, 94), Image.Resampling.LANCZOS)
        for place, page in ((x + 8, DARK), (x + 196, LIGHT)):
            pen.rectangle((place, y + tall + 8, place + 180, y + tall + 114), fill=page)
            sheet.paste(small, (place + 6, y + tall + 14))
        picked = chosen.index(c) + 1 if c in chosen else 0
        checks = c.checks
        lines = [f'thumb{picked}.jpg' if picked else 'not chosen' if checks['passed'] else 'turned down',
                 f'{c.idea["style"]} / {c.layout}', f'{c.source.kind} {c.source.clip_id}'[:26],
                 f'score {c.score:.3f}' if checks['passed'] else ', '.join(checks['reasons'])[:26],
                 f'contrast {checks["contrast"]}  caps {checks["cap_small"]} px',
                 f'sharp {checks["sharpness"]}  light {checks["luma"]}']
        for number, line in enumerate(lines):
            colour = (255, 210, 31) if picked and number == 0 else (235, 235, 235) if checks['passed'] else (255, 140, 130)
            pen.text((x + 388, y + tall + 8 + 26 * number), line, font=words, fill=colour)
    return sheet


def phone_sheet(chosen: list) -> Image.Image:
    """The chosen thumbnails at the sizes a phone shows them (168 and 360 px wide), on the dark and the light page."""
    sheet = Image.new('RGB', (2 * 620, 40 + len(chosen) * 240), DARK)
    pen = ImageDraw.Draw(sheet)
    pen.rectangle((620, 0, 1240, sheet.height), fill=LIGHT)
    for row, c in enumerate(chosen):
        for left in (0, 620):
            y = 30 + row * 240
            sheet.paste(c.image.resize((168, 94), Image.Resampling.LANCZOS), (left + 30, y + 54))
            sheet.paste(c.image.resize((360, 202), Image.Resampling.LANCZOS), (left + 228, y))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--paint', nargs='*', default=[])
    parser.add_argument('--models', action='store_true')
    parser.add_argument('--footage', nargs='*', default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    job = from_run(args.run) if args.run else json.loads(args.plan.read_text(encoding='utf-8')) if args.plan else SAMPLE
    clips = [{'id': number, 'file': str(Path(file).resolve())} for number, file in enumerate(args.footage, 1)]
    painter, matcher, stop = (Handout(args.paint) if args.paint else None), None, None
    if args.models:
        import logging
        import threading
        from autopilot import THUMB_SECONDS, Budget
        from fit import Matcher
        from imagegen import Painter
        logging.basicConfig(level=logging.INFO, format='%(relativeCreated)7.0f ms %(name)s: %(message)s', force=True)
        matcher, painter = Matcher(device='cpu'), Painter()
        painter.load()  # Autopilot's painter is already loaded when the thumbnails are made: its budget starts after.
        stop = Budget(threading.Event(), THUMB_SECONDS)
    began = time.perf_counter()
    with tempfile.TemporaryDirectory() as empty:
        made = thumbs.long_candidates(
            plan=job['plan'], chapters=job['chapters'], starts=job.get('starts') or [], studio=not clips,
            work=args.work or Path(empty), shown=clips, cover=None, painter=painter, matcher=matcher, stop=stop)
    if hasattr(painter, 'close'):
        painter.close()
    chosen = thumbs.choose(made, 3, face_first=not clips)
    passed = sum(c.checks['passed'] for c in made)
    print(f'{len(made)} candidates in {time.perf_counter() - began:.1f} s, {passed} passed the checks')
    for c in sorted(made, key=lambda c: (not c.checks['passed'], -c.score)):
        result = f'score {c.score:.3f}' if c.checks['passed'] else 'turned down: ' + ', '.join(c.checks['reasons'])
        fit = c.source.seen.get('logits', {}).get(thumbs._wanted(c.idea))
        fit = f'  fit {fit:.2f}' if fit is not None else ''
        print(f'  {c.idea["style"]:7} {c.layout:10} {c.source.kind:8} {c.source.clip_id:18} "{c.notes["text"]}"  {result}{fit}')
    for number, c in enumerate(chosen, 1):
        thumbs.save_jpeg(c.image, args.out / f'thumb{number}.jpg')
        paid = c.idea.get('clock') or 'any time'
        print(f'thumb{number}.jpg: "{c.notes["text"]}" ({c.idea["style"]}, {c.layout}), pays off at {paid}')
    if made:
        contact_sheet(made, chosen).save(args.out / 'sheet.jpg', quality=90)
    if chosen:
        phone_sheet(chosen).save(args.out / 'small.jpg', quality=92)
    print(f'Saved in {args.out}')


if __name__ == '__main__':
    main()
