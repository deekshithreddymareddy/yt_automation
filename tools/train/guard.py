"""The fact guard: code, not a model, decides whether a rewritten scene may be used.

    from guard import check, keep_or_drop
    problems = check(scene, answer)          # [] = every tracked fact is still there and nothing was added

The small model rewrites style. Small models also lose a "not", turn 6 into 60 and invent a coat. So its answer is used only
when this file finds nothing wrong; otherwise the scene stays exactly as Claude wrote it. A refusal costs nothing, a wrong
fact costs the channel, so every doubt is a refusal.

What it compares: numbers (digits or words, with their unit), dates, times, names, quotes, every "not", words that mark a
guess or a rough figure, he/she, [pause], and how many new words came in. What it cannot do: understand. "He locked the
door" for "He closed the door" passes; that is why the job is style only and the owner still reads the script.

Standard library only, so it runs in the app, in the training environment and in the tests.
"""
from __future__ import annotations

from collections import Counter
import re
import unicodedata

NEW_WORDS = 0             # A content word the scene does not have is a new fact until somebody has read it (SAFE_NEW aside).
LOST_WORDS = 0.35         # More of the scene's own content words gone than this: something was left out.
LENGTH = (0.6, 1.5)       # Shorter has dropped something, longer has added something.

SMALL = {word: value for value, word in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen '
    'eighteen nineteen'.split())}
TENS = {word: 10 * value for value, word in enumerate('twenty thirty forty fifty sixty seventy eighty ninety'.split(), 2)}
SCALES = {'hundred': 100, 'thousand': 1000, 'million': 10 ** 6, 'billion': 10 ** 9}
ORDINALS = {word: value for value, word in enumerate(
    'zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth '
    'fifteenth sixteenth seventeenth eighteenth nineteenth twentieth'.split())}
ORDINALS['thirtieth'] = 30
# Said loosely, but still an amount: "a couple of men" is two men.
AMOUNTS = {word: word for word in 'half quarter twice thrice double triple dozens hundreds thousands millions'.split()}
AMOUNTS.update(dozen='12', couple='2', pair='2', both='2')
MONTHS = ('january february march april may june july august september october november december jan feb mar apr jun jul '
          'aug sep sept oct nov dec').split()
MONTH = {name: name[:3] for name in MONTHS}
UNITS = {unit: words.split()[0] for words in (
    'mile miles', 'km kilometer kilometers kilometre kilometres', 'foot feet ft', 'inch inches', 'yard yards',
    'meter meters metre metres', 'cm centimeter centimeters centimetre centimetres', 'pound pounds lb lbs', 'kg kilo kilos kilogram kilograms',
    'ton tons tonne tonnes', 'degree degrees', 'percent', 'dollar dollars', 'cent cents', 'second seconds', 'minute minutes',
    'hour hours', 'day days', 'night nights', 'week weeks', 'month months', 'year years', 'decade decades', 'century centuries',
    'knot knots', 'acre acres', 'gallon gallons', 'liter liters litre litres') for unit in words.split()}
AM, PM = {'amhour', 'morning'}, {'pmhour', 'afternoon', 'evening', 'night', 'tonight'}

NOT = re.compile(r"n't$|^(?:not|never|no|nobody|none|nothing|nowhere|neither|nor|without|cannot|"
                 r"fail(?:s|ed)?|refus(?:e|es|ed)|hardly|barely|scarcely|unable)$")  # "failed to light it" is a "not" too.
FLAT_NOT = 'dont didnt isnt wasnt werent cant couldnt wont wouldnt shouldnt havent hasnt hadnt arent doesnt aint'.split()
MAYBE = set('probably maybe perhaps might possibly apparently likely seems seemed reportedly supposedly allegedly presumably '
            'unlikely'.split())
MUST = re.compile(r"\b(?:must|may|could)(?:n't| not)? (?:have|'ve|be)\b|\b(?:it is|it was) (?:thought|believed|said)\b", re.I)
ROUGH = set('about around roughly nearly almost approximately over under above below least most than some'.split())
# A mind nobody can check. The owner's rule: a person's thoughts are only ever a guess.
FEELINGS = set('afraid scared terrified frightened fear feared happy sad angry furious nervous worried anxious lonely calm relieved '
               'desperate horrified shocked proud jealous guilty ashamed excited panicked panic eerie creepy horrifying chilling '
               'haunting mysterious sinister'.split())
# Ordinary words of talk that may come in although the scene has none like them. Nothing here says what happened.
SAFE_NEW = set('anyhow basically honestly simply whole thing bunch guess mean suppose figured careful'.split())
# One of these for the other turns a fact round, and no other rule here would see it.
OPPOSITES = [tuple(set(side.split()) for side in pair.split('/')) for pair in (
    'open opened/closed close shut', 'up/down', 'before/after', 'alive/dead', 'left/right', 'first/last', 'locked/unlocked', 'lit light/dark unlit',
    'empty/full', 'north/south', 'east/west', 'arrived arrive came/left leave', 'found/lost', 'inside/outside', 'early/late', 'warm hot/cold', 'dry/wet', 'day/night',
    'above/below', 'older/younger', 'more/less fewer', 'safe/dangerous', 'calm/rough')]
# From the owner's story prompt: a rewrite must not bring these in.
NEVER = re.compile(r"remember th(?:is|at)\b|keep (?:that|this) in mind|come back to (?:that|this)|here(?:'s| is) the thing|"
                   r"little did (?:they|he|she) know|(?:what|here's what) happened next|here(?:'s| is) what we know|was simple\b|"
                   r"\bsubscribe\b|\blike and\b|^(?:sure|certainly|here(?:'s| is) (?:the|a|your))\b", re.I)

# Words that carry no fact. Bringing one in, or starting a sentence with one, is never "something new".
PLAIN = set('''a an the this that these those there here it its he him his she her hers they them their theirs we us our you your i me my
myself himself herself itself themselves and or but so if then than as at by for from in into of off on onto out over to too up upon
with about above across after again against ago all along already also although always am among another any anybody anyone anything
anyway apart are around away back be because been before began behind being below beneath beside besides between beyond both bit
can came come comes coming could did do does doing done down during each either else end ended enough even ever every everybody
everyone everything except far few finally first found get gets getting go goes going gone got had half has have having hold how
however inside instead is just keep kept kind knew know last late later least left less let like little long look looked lot lots
made make many may maybe me mean might more most much must near nearly next now of okay old once one only other others ought own
part past perhaps place probably put quite rather really right said same saw say see seem seemed seen set several shall should
show side since some somebody somehow someone something sometimes somewhere soon sort still such take taken tell thing things think
though thought through time together told took toward towards turn turned under until up use used very wait was way well went were
what whatever when whenever where whether which while who whole whom whose why will with within would yes yet anymore
actually exactly suddenly slowly quickly quietly straight right okay alright yeah oh well meanwhile eventually afterwards
start started starting stop stopped stood stand sat sit lay lie ran run walk walked call called ask asked gave give given left
leave want wanted need needed try tried happen happened pretty big small good bad man men woman women people guy guys kid kids
work worked hear heard turns gotten stuff everywhere heading headed picked pick reached reach
mom dad mother father inside outside nah nope yep hey please sorry hello thanks'''.split())

IRREGULAR = {past: base for base, pasts in {
    'hear': 'heard', 'light': 'lit', 'see': 'saw seen', 'find': 'found', 'know': 'knew known', 'go': 'went gone', 'come': 'came', 'take': 'took taken',
    'tell': 'told', 'say': 'said', 'leave': 'left', 'make': 'made', 'think': 'thought', 'get': 'got gotten', 'give': 'gave given',
    'run': 'ran', 'stand': 'stood', 'sleep': 'slept', 'speak': 'spoke spoken', 'write': 'wrote written', 'break': 'broke broken',
    'lose': 'lost', 'keep': 'kept', 'feel': 'felt', 'bring': 'brought', 'buy': 'bought', 'drive': 'drove driven', 'eat': 'ate eaten',
    'fall': 'fell fallen', 'wake': 'woke woken', 'wear': 'wore worn', 'child': 'children', 'man': 'men', 'woman': 'women',
    'foot': 'feet', 'shoot': 'shot', 'hold': 'held', 'send': 'sent', 'sit': 'sat', 'do': 'did done', 'begin': 'began begun',
    'have': 'had has', 'meet': 'met', 'pay': 'paid', 'freeze': 'froze frozen', 'tear': 'tore torn', 'hide': 'hid hidden'}.items()
    for past in pasts.split()}

WORD = re.compile(r"\d{1,2}:\d{2}|[$£€]?\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th|s)?(?![\w])%?|[^\W\d_]+(?:['-][^\W\d_]+)*|\d+|[^\w\s]")
QUOTE = re.compile(r'"([^"]+)"')
SINGLE = re.compile(r"(?<!\w)'((?:[^']|(?<=\w)'(?=\w))+)'(?!\w)")  # 'Go home,' he said: but not the marks of don't and Jim's.
PAUSE = re.compile(r'\[pause\]', re.I)
ABBREVIATION = re.compile(r'\b(?:Dr|Mr|Mrs|Ms|St|Mt|Jr|Sr|Prof|Capt|Lt|Col|Gen|Sgt|vs|No)\.|\b(?:[A-Za-z]\.){2,}')


def tidy(text: str) -> str:
    """Straight quotes, no accents, a.m./p.m. in one form, one space: two ways of typing a thing are not two things."""
    text = unicodedata.normalize('NFKD', str(text or ''))
    text = ''.join(char for char in text if not unicodedata.combining(char))
    text = text.translate({0x2018: "'", 0x2019: "'", 0x201c: '"', 0x201d: '"', 0x2013: ' - ', 0x2014: ' - ', 0x00a0: ' '})
    # Not 'am': "I am" is not a time. A full stop after it may also end the sentence, so it stays when a capital follows.
    text = re.sub(r'(?<=\d)\s*([ap])\.?m\b\.?(?=(\s+[A-Z])?)', lambda m: f' {m[1].lower()}mhour' + ('.' if m[2] else ''), text, flags=re.I)
    text = re.sub(r'\b([ap])\.m\.(?=(\s+[A-Z])?)', lambda m: f'{m[1].lower()}mhour' + ('.' if m[2] else ''), text, flags=re.I)
    return ' '.join(text.split())


def sentences(text: str) -> list[str]:
    shielded = ABBREVIATION.sub(lambda found: found.group().replace('.', '\0'), tidy(PAUSE.sub(' ', text)))
    parts = re.split(r'(?<=[.!?])\s+|(?<=[.!?]")\s+', shielded)
    return [part.replace('\0', '.').strip() for part in parts if re.search(r'\w', part)]


def stem(word: str) -> str:
    word = word.lower().replace("'s", '').replace("'", '')
    if word in IRREGULAR:
        return IRREGULAR[word]
    for ending, put in (('ies', 'y'), ('ied', 'y'), ('ing', ''), ('ed', ''), ('es', ''), ('s', ''), ('ly', '')):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and not word.endswith('ss'):
            word = word[:-len(ending)] + put
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in 'aeiousl':      # stopped -> stopp -> stop
        word = word[:-1]
    return word[:-1] if len(word) > 3 and word.endswith('e') else word            # close/closed -> clos


def _tokens(text: str) -> list[str]:
    found = []
    for token in WORD.findall(tidy(text)):
        parts = token.split('-')
        # 'twenty-two', 'five-foot' and 'four-wheeled' are read word by word; 'half-buried' is not an amount.
        figure = len(parts) > 1 and any(parts[0].lower() in group for group in (SMALL, TENS, SCALES, ORDINALS))
        found.extend(parts if figure else [token])
    return found


def _spoken(run: list[str]) -> list[str]:
    """The figures in a run of number words: 'nineteen fifty nine' is one year, 'six forty' is a clock time, two figures."""
    out: list[str] = []
    whole = part = 0
    open_ = False                    # Is a figure being read?
    last = ''

    def close():
        nonlocal whole, part, open_
        if open_:
            out.append(str(whole + part))
        whole, part, open_ = 0, 0, False

    index = 0
    while index < len(run):
        word = run[index]
        if word == 'point':
            digits = ''
            while index + 1 < len(run) and run[index + 1] in SMALL:
                index += 1
                digits += str(SMALL[run[index]])
            if open_ and digits:
                out.append(f'{whole + part}.{digits}')
                whole, part, open_ = 0, 0, False
        elif word in SCALES:
            if SCALES[word] == 100:
                part = max(part, 1) * 100
            else:
                whole, part = whole + max(part, 1) * SCALES[word], 0
            open_ = True
        elif word in TENS:
            value = TENS[word]
            if open_ and last not in SCALES and 10 <= part < 100:
                if part in (18, 19, 20) or 13 <= part <= 17:           # nineteen fifty: a year
                    part = part * 100 + value
                else:
                    close()
                    part, open_ = value, True
            elif open_ and last not in SCALES:
                close()
                part, open_ = value, True
            else:
                part, open_ = part + value, True
        else:
            value = SMALL[word]
            if not open_ or last in SCALES or (last in TENS and 0 < value < 10):
                part, open_ = part + value, True
            elif 13 <= part <= 20 and (last == 'oh' or value >= 10):    # nineteen oh five, nineteen fourteen; not ten oh five
                part = part * 100 + value
            else:
                close()
                part, open_ = value, True
        last = word
        if word in SMALL and index + 1 < len(run) and run[index + 1] == 'oh':
            last = 'oh'
            index += 1
        index += 1
    close()
    return out


def numbers(text: str) -> list[tuple[str, str, str]]:
    """Every figure in order as (value, unit, the noun after it). '1959', 'nineteen fifty-nine' -> ('1959', '', ...)."""
    tokens = _tokens(PAUSE.sub(' ', text))
    low = [token.lower() for token in tokens]
    found: list[tuple[str, int, int]] = []       # value, first token, token after it
    index = 0
    while index < len(low):
        word = low[index]
        if word in SMALL or word in TENS:
            end = index
            while end < len(low) and (low[end] in SMALL or low[end] in TENS or low[end] in SCALES
                                      or (low[end] in ('point', 'oh') and end + 1 < len(low) and low[end + 1] in SMALL)
                                      or (low[end] == 'and' and low[end - 1] in SCALES and end + 1 < len(low)
                                          and (low[end + 1] in SMALL or low[end + 1] in TENS))):
                end += 1
            tail = low[end] if end < len(low) else ''
            values = _spoken([item for item in low[index:end] if item != 'and'])
            if tail in ORDINALS and low[end - 1] in TENS and ORDINALS[tail] < 10:            # twenty second
                values[-1] = f'#{int(values[-1]) + ORDINALS[tail]}'
                end += 1
            elif re.fullmatch(r'(?:' + '|'.join(TENS) + r')', (tail[:-3] + 'y') if tail.endswith('ies') else '') and values \
                    and 13 <= int(float(values[-1])) <= 20:                                     # nineteen fifties
                values[-1] = f"{int(values[-1]) * 100 + TENS[tail[:-3] + 'y']}s"
                end += 1
            found.extend((value, index, end) for value in values)
            index = end
            continue
        if re.match(r'[$£€]?\d', word):
            clock = re.fullmatch(r'(\d{1,2}):(\d{2})', word)
            if clock:
                found.append((str(int(clock[1])), index, index + 1))
                if int(clock[2]):
                    found.append((str(int(clock[2])), index, index + 1))
            else:
                value = re.sub(r'[,$£€%]', '', word)
                ordinal = re.fullmatch(r'(\d+)(?:st|nd|rd|th)', value)
                value = f'#{ordinal[1]}' if ordinal else value
                end = index + 1
                if end < len(low) and low[end] in SCALES and re.fullmatch(r'[\d.]+', value):
                    value = f'{float(value) * SCALES[low[end]]:.10g}' if float(value) * SCALES[low[end]] < 1e10 \
                        else str(int(float(value) * SCALES[low[end]]))
                    end += 1
                found.append((value, index, end))
            index += 1
            continue
        if word in AMOUNTS and (word != 'pair' or low[index - 1:index] != ['the']):
            found.append((AMOUNTS[word], index, index + 1))
        elif word in ORDINALS and word not in ('first', 'second'):
            found.append((f'#{ORDINALS[word]}', index, index + 1))
        elif word in ('first', 'second'):
            # "At first" and "a second later" are talk; "the second man" and "February second" are facts.
            near = low[max(0, index - 2):index] + low[index + 1:index + 3]
            if any(item in MONTH for item in near) or (word == 'second' and low[index - 1:index] == ['the']):
                found.append((f'#{ORDINALS[word]}', index, index + 1))
        index += 1
    out = []
    for value, start, end in found:
        near = low[max(0, start - 2):start] + low[end:end + 2]
        if value.startswith('#') and any(item in MONTH for item in near):
            value = value[1:]                                                 # February 2nd = February 2 = the second of February
        after = [item for item in low[end:end + 3] if item not in ('of', '-', 'and', 'the', 'other', 'more')]
        unit = UNITS.get(after[0], '') if after and re.match(r'[a-z]', after[0]) else ''
        shown = low[start] if start < len(low) else ''
        unit = 'dollar' if shown.startswith('$') else 'percent' if shown.endswith('%') or after[:1] == ['%'] else unit
        noun = after[0] if after and re.fullmatch(r"[a-z'-]+", after[0]) and after[0] not in PLAIN - {'men', 'women', 'people', 'man', 'woman'} \
            and not unit and after[0] not in MONTH and not after[0].endswith('mhour') else ''
        if value == '1' and shown == 'one' and not (unit or after[:1] in (["o'clock"], ['amhour'], ['pmhour'])):
            continue                      # "one of them", "one man": a pronoun or an article, both ways of talking are right
        out.append((value, unit, stem(noun) if noun else ''))
    return out


def names(text: str, known: set[str] = frozenset()) -> list[str]:
    """Names in order, lower case. A sentence's first word counts too, unless it is an ordinary word."""
    lower = {token.lower() for token in _tokens(text) if token[:1].islower()} | set(known)
    found = []
    for sentence in sentences(re.sub(r'"', ' " ', text)):
        first = True
        for token in _tokens(sentence):
            if not re.match(r'[^\W\d_]', token):
                first = first or token == '"' or token == ':'
                continue
            word = re.sub(r"'s?$", '', token).lower()
            capital = token[0].isupper() and token not in ('I', "I'm", "I'd", "I'll", "I've")
            contraction = re.sub(r"(?:n't|'(?:s|d|ll|re|ve|m))$", '', token.lower())
            ordinary = (contraction in PLAIN or word in PLAIN or word in lower or NOT.search(word) or word in FLAT_NOT or word in MAYBE
                        or word in SMALL or word in TENS or word in ORDINALS or word in SCALES or word in AMOUNTS or word in ROUGH)
            if capital and word in MONTH:
                found.append(MONTH[word])
            elif capital and not (first and ordinary) and word not in ('amhour', 'pmhour'):
                found.append(word)
            first = False
    return found


def quotes(text: str) -> list[str]:
    text = tidy(text)
    said = [(found.start(), found[1]) for found in QUOTE.finditer(text)] + [(found.start(), found[1]) for found in SINGLE.finditer(QUOTE.sub(
        lambda found: ' ' * len(found.group()), text))]
    return [' '.join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", part.lower())) for _, part in sorted(said)]


def nots(text: str) -> list[tuple[str, list[str]]]:
    """Each "not" with the content words it is about: the next three of its clause, or the last two before it."""
    found = []
    for sentence in (clause for said in sentences(text) for clause in re.split(r'[,;:]|\b(?:but|and|so)\b', said)):
        words = [token.lower() for token in _tokens(sentence) if re.match(r'[^\W\d_]', token)]
        for index, word in enumerate(words):
            if NOT.search(word) or word in FLAT_NOT:
                about = [stem(item) for item in words[index + 1:] if item not in FILLER][:3] \
                    or [stem(item) for item in words[:index] if item not in FILLER][-2:]
                found.append((word, about))
    return found


# For the "not" check only: little words that can stand between the "not" and what it is about.
FILLER = set('''a an the this that these those it he him his she her they them their we us our you your i me my to of in on at by for from
with and or but so as is was were are be been being do did does had has have will would could can should any ever even one body really
quite just at all there anything anyone anybody single'''.split())


def _missing(before: Counter, after: Counter) -> tuple[list, list]:
    return list((before - after).elements()), list((after - before).elements())


def _order(text: str) -> set[tuple[str, str]]:
    """Pairs of names in the order one sentence says them: 'Zina called Igor' must not become 'Igor called Zina'."""
    pairs = set()
    for sentence in sentences(text):
        said = names(sentence)
        pairs |= {(a, b) for i, a in enumerate(said) for b in said[i + 1:] if a != b}
    return pairs


def check(before: str, after: str) -> list[str]:
    """Why this answer may not be used. Empty: every tracked fact is still there, and none was added."""
    problems: list[str] = []
    if not re.search(r'\w', after or ''):
        return ['the answer is empty']
    foreign = {char for char in after if char.isalpha() and 'LATIN' not in unicodedata.name(char, '')} - set(before)
    if foreign:
        return ['the answer has letters of another alphabet']                  # Qwen slips into Chinese now and then.
    if re.search(r'^\s*(?:#|[-*] |\d+[.)] )|\*\*|<\w+', after, re.M) and not re.search(r'^\s*(?:#|[-*] |\d+[.)] )|\*\*|<\w+', before, re.M):
        problems.append('the answer has headings, a list or marks nobody can say')
    said_before, said_after = tidy(before), tidy(after)
    phrase = NEVER.search(said_after)
    if phrase and not re.search(re.escape(phrase.group()), said_before, re.I):
        problems.append(f'banned phrase: "{phrase.group()}"')
    sizes = [len(re.findall(r'\w+', text)) for text in (said_before, said_after)]
    if not LENGTH[0] * sizes[0] - 3 <= sizes[1] <= LENGTH[1] * sizes[0] + 3:
        problems.append(f'length went from {sizes[0]} to {sizes[1]} words')
    if len(PAUSE.findall(before)) != len(PAUSE.findall(after)):
        problems.append('a [pause] was added or lost')

    # Numbers, dates, times: same figures, same units, same order.
    old, new = numbers(before), numbers(after)
    lost, added = _missing(Counter(n[0] for n in old), Counter(n[0] for n in new))
    problems += [f'number lost: {value}' for value in lost] + [f'number added: {value}' for value in added]
    if not lost and not added:
        if [n[0] for n in old] != [n[0] for n in new]:
            problems.append('the numbers come in another order')
        else:
            nouns = {n[2] for n in old if n[2]}
            for (value, unit, noun), (_, unit_now, noun_now) in zip(old, new):
                if unit != unit_now and (unit or value not in ('1',)):
                    problems.append(f'the unit of {value} changed: {unit or "none"} to {unit_now or "none"}')
                elif noun and noun_now and noun != noun_now and noun_now in nouns:
                    problems.append(f'{value} now counts "{noun_now}", not "{noun}"')
    for halves, label in ((AM, 'a.m.'), (PM, 'p.m.')):
        was = {word.lower() for word in _tokens(before)} & halves
        now = {word.lower() for word in _tokens(after)} & halves
        if (label[0] + 'mhour' in was and not now) or (label[0] + 'mhour' in now and not was):
            problems.append(f'{label} was added or lost')

    # Names. A word that is lower case anywhere in either text is not a name because one sentence happens to start with it.
    small = {token.lower() for token in _tokens(before) + _tokens(after) if token[:1].islower()}
    opening = {token.lower() for text in (before, after) for sentence in sentences(text) for token in _tokens(sentence)[:1]}
    first, second = names(before, small & opening), names(after, small & opening)
    everything = {token.lower() for token in _tokens(before)} | {re.sub(r"'s?$", '', token).lower() for token in _tokens(before)}
    said_now = {token.lower() for token in _tokens(after)}
    problems += [f'name lost: {name}' for name in sorted(set(first) - set(second)) if name not in said_now
                 and f"{name}'s" not in said_after.lower()]
    problems += [f'name added: {name}' for name in sorted(set(second) - set(first)) if name not in everything]
    turns = [list(dict.fromkeys(name for name in said if name in set(first) & set(second))) for said in (first, second)]
    if turns[0] != turns[1]:
        problems.append('the people come in another order: ' + ', '.join(turns[1][:4]))
    was, now = _order(before), _order(after)
    problems += [f'"{a}" and "{b}" changed places' for a, b in sorted(now - was) if (b, a) in was]

    # Quotes: word for word, in order, and still said by the same person.
    if quotes(before) != quotes(after):
        problems.append('a quote was changed, added or lost')
    else:
        for said in quotes(before):
            # A quote that ends a sentence leaves its full stop behind, or the next word looks like a name.
            who = [set(names(QUOTE.sub(lambda q: ' . ' if q[1][-1:] in '.?!' else ' ', s))) for text in (before, after) for s in _with(text, said)]
            if len(who) == 2 and who[0] and who[1] and not who[0] & who[1]:
                problems.append(f'the quote "{said[:40]}" has another speaker')

    # Every "not", and what it is about.
    old_nots, new_nots = nots(before), nots(after)
    if len(old_nots) != len(new_nots):
        problems.append(f'"not" count went from {len(old_nots)} to {len(new_nots)}')
    else:
        problems += [f'"{new[0]}" is about something else now' for old, new in zip(old_nots, new_nots)
                     # The verb and what it is done to: "did not lock the door" for "did not lock the gate" is another fact.
                     if old[1] and new[1] and len(set(old[1]) & set(new[1])) < min(2, len(set(old[1])), len(set(new[1])))]

    # A guess stays a guess, a rough figure stays rough, and no guess is added to a plain fact either.
    guess = [sum(word in MAYBE for word in re.findall(r'[a-z]+', text.lower())) + len(MUST.findall(text)) for text in (said_before, said_after)]
    if guess[0] != guess[1] and (min(guess) == 0 or guess[1] < guess[0]):
        problems.append('a guess became a fact' if guess[1] < guess[0] else 'a fact became a guess')
    rough = [_rough(text) for text in (before, after)]
    if rough[0] != rough[1]:
        problems.append('a rough figure became exact, or an exact one rough')

    # He, she, feelings, and anything else that was not there.
    words = [Counter(token.lower() for token in _tokens(text)) for text in (before, after)]
    for group in (('he', 'him', 'his', 'himself'), ('she', 'her', 'hers', 'herself')):
        if any(words[1][word] for word in group) and not any(words[0][word] for word in group):
            problems.append(f'"{group[0]}" was added')
    problems += [f'feeling added: {word}' for word in sorted(set(words[1]) & FEELINGS) if stem(word) not in {stem(w) for w in words[0]}]
    known = {stem(part) for token in words[0] for part in (token, *token.split('-'))}
    fresh = [word for word in words[1] if re.fullmatch(r"[a-z][a-z'-]{2,}", word) and stem(word) not in known
             and re.sub(r"(?:n't|'\w+)$", '', word) not in PLAIN and word not in FLAT_NOT and not NOT.search(word)
             and word not in SMALL and word not in TENS and word not in SCALES and word not in ORDINALS]
    # Units, months and the time of day are compared with their figures above: "percent" for "%" is not a new word.
    fresh = [word for word in fresh if word not in SAFE_NEW and word not in UNITS and word not in MONTH and word not in AM | PM]
    if len(fresh) > NEW_WORDS:
        problems.append('too many new words: ' + ', '.join(sorted(fresh)[:8]))
    for sides in OPPOSITES:
        change = [sum(words[1][word] - words[0][word] for word in side) for side in sides]
        if min(change) < 0 < max(change):
            problems.append('turned round: ' + ' / '.join(sorted(sides[0])[:1] + sorted(sides[1])[:1]))
    now = {stem(part) for token in words[1] for part in (token, *token.split('-'))}
    ours = [word for word in words[0] if re.fullmatch(r"[a-z][a-z'-]{2,}", word) and word not in PLAIN]
    gone = [word for word in ours if stem(word) not in now]
    if len(gone) > max(3, LOST_WORDS * len(ours)):
        problems.append('too much left out: ' + ', '.join(sorted(gone)[:8]))
    return problems


def _with(text: str, said: str) -> list[str]:
    """The sentence that holds this quote (a quote can hold several sentences, so the text around it is taken)."""
    flat = tidy(text)
    for found in QUOTE.finditer(flat):
        if quotes(found.group()) == [said]:
            start = max(flat.rfind(mark, 0, found.start()) for mark in ('. ', '! ', '? ')) + 1
            ends = [flat.find(mark, found.end()) for mark in ('. ', '! ', '? ')]
            return [flat[start:min((end for end in ends if end >= 0), default=len(flat))]]
    return []


def _rough(text: str) -> int:
    """How many figures are said roughly: 'about 300 feet', 'nearly forty'."""
    tokens = [token.lower() for token in _tokens(text)]
    figure = lambda token: bool(re.match(r'[$£€]?\d', token)) or token in SMALL or token in TENS or token in AMOUNTS
    return sum(token in ROUGH and any(figure(item) for item in tokens[index + 1:index + 3] if item != 'one')
               and not (token in ('over', 'most', 'some', 'under', 'around', 'above', 'below') and tokens[index + 1:index + 2] and
                        tokens[index + 1] in ('the', 'at', 'in', 'on')) for index, token in enumerate(tokens))


def keep_or_drop(scene: str, answer: str) -> dict:
    """The text to use, and why. A refused answer changes nothing: the fact-checked scene goes on as it was."""
    problems = check(scene, answer)
    return {'text': scene if problems else answer.strip(), 'used': not problems, 'problems': problems}


def rewrite(scene: str, ask, tries: int = 2) -> dict:
    """ask(messages, attempt) -> str is the model (a fake in the tests). At most `tries` answers, then the scene stays."""
    from job import messages
    problems: list[str] = []
    for attempt in range(tries):
        try:
            answer = ask(messages(scene), attempt)
        except Exception as error:                      # The model being off must never stop a video.
            return {'text': scene, 'used': False, 'problems': [f'the local model did not answer: {type(error).__name__}']}
        kept = keep_or_drop(scene, answer)
        if kept['used']:
            return kept
        problems = kept['problems']
    return {'text': scene, 'used': False, 'problems': problems}


if __name__ == '__main__':
    import sys
    from pathlib import Path
    if len(sys.argv) != 3:
        sys.exit('usage: python guard.py scene.txt answer.txt')
    wrong = check(*(Path(path).read_text(encoding='utf-8') for path in sys.argv[1:]))
    print('\n'.join(wrong) if wrong else 'OK: every tracked fact is still there and none was added.')
    sys.exit(bool(wrong))
