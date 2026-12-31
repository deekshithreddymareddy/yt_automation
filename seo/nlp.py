"""Unicode-aware extraction and lexical similarity. No hidden model downloads."""
from __future__ import annotations

from collections import Counter
import math
import re
import unicodedata

STOP = set('a an the and or but is are was were be been to of for in on with from this that it your you we our how what why when which can do does about into as at by'.split())
STOP.update('यह है हैं और का की के को में से एक लिए क्या कैसे क्यों ఈ ఇది ఒక మరియు లో కు తో ఎలా ఏమిటి'.split())
CONCEPTS = [set(group.split('|')) for group in (
    'tutorial|guide|learn|learning|పాఠం|నేర్చుకోండి|सीखें|गाइड',
    'beginner|beginners|basic|basics|ప్రారంభం|ప్రాథమిక|शुरुआती|बुनियादी',
    'cost|price|budget|ఖర్చు|ధర|कीमत|लागत',
    'review|comparison|compare|versus|సమీక్ష|పోలిక|समीक्षा|तुलना',
    'video|videos|వీడియో|वीडियो', 'edit|editing|ఎడిటింగ్|एडिटिंग',
)]


def clean(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).split())


def tokens(text, *, stop=True):
    # Python's \w drops Indic combining marks. Preserve letters AND marks.
    chunks, current = [], []
    for char in unicodedata.normalize('NFKC', text).casefold():
        if unicodedata.category(char)[0] in ('L', 'M', 'N'):
            current.append(char)
        elif current:
            chunks.append(''.join(current)); current = []
    if current:
        chunks.append(''.join(current))
    return [t for t in chunks if not stop or t not in STOP]


def canonical(text):
    return ' '.join(tokens(text, stop=False))


def contains(text, phrase):
    target = canonical(phrase)
    return bool(target) and (' ' + target + ' ') in (' ' + canonical(text) + ' ')


def unique(values):
    result, seen = [], set()
    for value in values:
        value = clean(value)
        key = canonical(value)
        if key and key not in seen:
            seen.add(key); result.append(value)
    return result


def features(text):
    counts = Counter(tokens(text))
    for index, group in enumerate(CONCEPTS):
        if set(counts) & group:
            counts[f'concept:{index}'] += 1
    return counts


def similarity(a, b):
    x, y = features(a), features(b)
    denominator = math.sqrt(sum(v*v for v in x.values()) * sum(v*v for v in y.values()))
    return sum(v*y[k] for k, v in x.items()) / denominator if denominator else 0.0


def relevance(phrase, source):
    terms = set(tokens(phrase))
    if not terms:
        return 0.0
    coverage = len(terms & set(tokens(source))) / len(terms)
    return min(1.0, .8 * coverage + .2 * similarity(phrase, source))


def extract(text, limit=20):
    counts = Counter()
    for sentence in re.split(r'[.!?\n।]', text):
        words = tokens(sentence, stop=False)
        for length in (1, 2, 3):
            for i in range(len(words)-length+1):
                chunk = words[i:i+length]
                if chunk[0] in STOP or chunk[-1] in STOP or not any(len(w) > 2 for w in chunk):
                    continue
                phrase = ' '.join(chunk)
                if len(phrase) <= 100:
                    counts[phrase] += 1
    return sorted(counts, key=lambda p: (-counts[p] * (1 + .25 * len(tokens(p))), p))[:limit]


def intent(text):
    t = set(tokens(text, stop=False))
    if t & {'buy', 'price', 'cost', 'ధర', 'కొనాలి', 'कीमत', 'खरीदें'}:
        return 'commercial'
    if t & {'vs', 'versus', 'review', 'comparison', 'సమీక్ష', 'తులన', 'तुलना', 'समीक्षा'}:
        return 'comparison'
    if '?' in text or t & {'how', 'what', 'why', 'ఎలా', 'ఏమిటి', 'क्या', 'कैसे', 'क्यों'}:
        return 'question'
    return 'informational'


def language_matches(text, language):
    letters = [c for c in text if unicodedata.category(c).startswith('L')]
    if not letters:
        return False
    if language == 'te':
        return any('\u0c00' <= c <= '\u0c7f' for c in letters)
    if language == 'hi':
        return any('\u0900' <= c <= '\u097f' for c in letters)
    return sum('LATIN' in unicodedata.name(c, '') for c in letters) / len(letters) > .5


def utf8_trim(text, limit=5000):
    return text.encode('utf-8')[:limit].decode('utf-8', errors='ignore').rstrip()


def tag_cost(tags):
    # YouTube counts commas and quotes around tags containing spaces.
    return sum(len(t) + (2 if ' ' in t else 0) for t in tags) + max(0, len(tags)-1)


def fit_tags(tags, budget=500):
    result = []
    for tag in unique(tags):
        if '<' in tag or '>' in tag:
            continue
        if tag_cost(result + [tag]) <= budget:
            result.append(tag)
    return result
