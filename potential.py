"""How well a finished long video is likely to do, 1 to 10, from things that can be measured, each with its reason.

Until 29 December 2026 every told story carried "View potential 5/10": a number written into the code, that nobody had measured.
This looks at the five things that decide whether a stranger clicks and stays: how many people care about the story, the title, the
thumbnail, the first half minute, and the rest of the video. It is this app's own estimate and no promise: YouTube decides, and the
weights are a judgement until the channel has results of its own to set them by. Pure: no network, no Claude, no model.
"""
from __future__ import annotations

import math
import re

WEIGHTS = {'story': 0.35, 'title': 0.2, 'thumbnail': 0.2, 'opening': 0.1, 'holding': 0.15}
LABELS = {'story': 'The story', 'title': 'The title', 'thumbnail': 'The thumbnail', 'opening': 'The first half minute',
          'holding': 'Picture, cut and sound'}
WEAK_LINK = 3.0      # The whole is never more than this above its weakest click part: nobody sees a good video behind a bad thumbnail.
CLICK = ('story', 'title', 'thumbnail')
BEST_RULED = 9.0     # A title and a thumbnail that break no rule can still be dull: only viewers give the last point.
OPENING_WORDS = 75   # What a told story says in its first half minute.
STUCK_OPENING = 15.0  # Seconds one picture may fill in the first half minute before the opening counts as stuck.
# Words of something odd, missing or not yet known. A title or an opening without any of them only names its subject.
OPEN = re.compile(r"\b(?:vanish\w*|disappear\w*|never|nobody|no one|nothing|without|missing|lost|gone|empty|alone|last|only|still|but|"
                  r"wrong|who|why|what|how|where|secret\w*|hidden|found|escap\w*|surviv\w*|stop(?:s|ped)?|silent|silence|"
                  r"isn't|wasn't|didn't|couldn't|doesn't|not|unsolved|mystery|strange\w*|trace)\b", re.I)
PERSON = re.compile(r"\b(?:he|she|they|m[ae]n|wom[ae]n|crew|family|captain|pilot|sergeant|keepers?|explorer|sailors?|girl|boy|nurse|doctor|"
                    r"detective|killer|somebody|someone|everyone|nobody)\b", re.I)
TALK = re.compile(r"\b(?:welcome|in this video|today we|subscribe|before we (?:start|begin)|hello|hey guys)\b", re.I)


def _held(value: float) -> float:
    return round(max(1.0, min(10.0, value)), 1)


def _story(readers) -> tuple[float, str]:
    if not isinstance(readers, (int, float)) or isinstance(readers, bool):
        return 5.0, 'Nobody has counted how many people read about it, so it is taken as an average story.'
    points = _held(1.0 + 4.0 * (math.log10(max(readers, 1)) - 3.0))   # 1,000 readers a month: 1. 10,000: 5. 100,000: 9.
    said = f'About {int(readers):,} people a month read about it on Wikipedia'
    return points, said + ('.' if points >= 8 else '; the strongest stories have 100,000.' if points >= 6
                           else ': few people know it. A better known story starts with far more viewers.')


def _title(title: str, name: str, known: bool | None) -> tuple[float, str]:
    text, points, why = ' '.join(str(title or '').split()), BEST_RULED, []
    if not text:
        return 1.0, 'There is no title.'
    said = bool(name) and name.casefold() in text.casefold()
    if known is False and said and text.casefold().startswith(name.casefold()):
        points -= 3.0
        why.append(f'it opens with "{name}", which hardly anybody knows')
    if known and name and not said:
        points -= 3.0
        why.append(f'it does not say "{name}", which people search for')
    if len(text) > 60:
        points -= 2.0
        why.append('it is cut off on a phone (over 60 characters)')
    rest = re.sub(re.escape(name), ' ', text, flags=re.I) if name else text
    if not OPEN.search(rest):
        points -= 2.0
        why.append('nothing in it is odd, missing or unanswered')
    if not PERSON.search(rest) and not said:
        points -= 1.0
        why.append('nobody is in it')
    if len(text) < 18:
        points -= 1.0
        why.append('it is too short to make anybody curious')
    return _held(points), (', and '.join(why)[:1].upper() + ', and '.join(why)[1:] + '.') if why else 'Short, clear, and it leaves something open.'


def _thumbnail(row: dict | None) -> tuple[float, str]:
    if not isinstance(row, dict) or not row:
        return 1.0, 'There is no thumbnail.'
    words = str(row.get('text') or '').split()
    clear = row.get('clear')
    clear = 0.6 if not isinstance(clear, (int, float)) or isinstance(clear, bool) else max(0.0, min(1.0, float(clear)))
    points, why = 1.0 + 3.5 * clear, []
    if clear < 0.75:
        why.append('what it shows is hard to see at the size of a phone')
    if row.get('people'):
        tall = row.get('face')   # The usual face, as a share of the thumbnail's height (thumbs.PEOPLE_CLEAR).
        seen = 1.0 if not isinstance(tall, (int, float)) or isinstance(tall, bool) else max(0.0, min(1.0, (float(tall) - 0.055) / 0.105))
        points += 0.5 + 2.5 * seen
        if seen < 0.5:
            why.append('its faces are too small to be seen on a phone')
    else:
        why.append('nobody is looking out of it')
    points += 1.0 * (row.get('source') == 'archive')
    if 1 <= len(words) <= 3 and len(' '.join(words)) <= 18:
        points += 1.5
    else:
        why.append('it has no words' if not words else 'its words are too long for one glance')
    if re.fullmatch(r'[\W\d]*(?:AM|PM|PAST|TO|MIDNIGHT|NOON|MILES?|YEARS?|DAYS?|ON|O\W?CLOCK|\s|\d|[:.,])+', ' '.join(words), re.I):
        points -= 1.5
        why.append(f'"{" ".join(words)}" says nothing to somebody who does not know the story')
    return _held(min(points, BEST_RULED)), (', and '.join(why)[:1].upper() + ', and '.join(why)[1:] + '.') if why else 'A real face, few words, clear when small.'


def _opening(script, first_shots: dict | None) -> tuple[float, str]:
    text = ' '.join(script if isinstance(script, (list, tuple)) else [str(script or '')]).split()
    first, head = ' '.join(text[:OPENING_WORDS]), ' '.join(text[:28])
    points, why = 10.0, []
    if not first:
        return 1.0, 'There is no script.'
    if TALK.search(first):
        points -= 4.0
        why.append('it greets the viewers before anything happens')
    if not PERSON.search(head):
        points -= 2.0
        why.append('nobody is in the first two sentences')
    if not OPEN.search(head):
        points -= 2.0
        why.append('nothing is odd in the first two sentences')
    longest = (first_shots or {}).get('longest')
    if isinstance(longest, (int, float)) and longest > 9.5:
        points -= 1.0 if longest <= STUCK_OPENING else 4.0   # One picture for most of the first half minute: the viewer is gone.
        why.append(f'one picture stays for {longest:.0f} seconds')
    return _held(points), (', and '.join(why)[:1].upper() + ', and '.join(why)[1:] + '.') if why else 'Somebody is in trouble within two sentences.'


def _holding(edit: dict | None, real) -> tuple[float, str] | None:
    if not isinstance(edit, dict):
        return None
    fail, warn = int(edit.get('fail') or 0), int(edit.get('warn') or 0)
    points, why = 10.0 - 2.0 * fail - 0.35 * warn, []
    if fail or warn:
        why.append(f'the edit check found {fail} fault{"" if fail == 1 else "s"} and {warn} small thing{"" if warn == 1 else "s"}')
    if isinstance(real, (int, float)) and not isinstance(real, bool):
        points -= max(0.0, 0.8 - float(real)) * 12
        why.append(f'{round(100 * real)}% of the pictures are real')
    return _held(points), ', and '.join(why)[:1].upper() + ', and '.join(why)[1:] + '.' if why else 'Nothing to put right.'


def rate(video: dict, *, readers=None, known: bool | None = None, name: str = '', edit: dict | None = None) -> dict:
    """{score, parts: [{part, label, score, why}], weakest} for a finished told story. A part nobody could measure is left out,
    and the others count for more. video: its record (title, thumbs, script, visuals)."""
    title = (video.get('seo') or {}).get('title') or video.get('title')
    found = {'story': _story(readers), 'title': _title(title, name, known), 'thumbnail': _thumbnail(next(iter(video.get('thumbs') or ()), None)),
             'opening': _opening(video.get('script'), edit), 'holding': _holding(edit, (video.get('visuals') or {}).get('real_of_pictures'))}
    parts = [{'part': part, 'label': LABELS[part], 'score': row[0], 'why': row[1]} for part, row in found.items() if row]
    whole = sum(WEIGHTS[row['part']] * row['score'] for row in parts) / sum(WEIGHTS[row['part']] for row in parts)
    lowest = min((row['score'] for row in parts if row['part'] in CLICK), default=whole)
    return {'score': _held(min(whole, lowest + WEAK_LINK)), 'parts': parts, 'weakest': min(parts, key=lambda row: row['score'])['part']}
