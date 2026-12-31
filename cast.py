"""Who a sentence of a true story is about, and whose photo a picture is (29 December 2026).

A trial of "Bonnie and Clyde" had eleven real photos of the two waiting while the lines about them were painted: people were known by
their surname alone. A story calls its people by their first names ("Clyde slows down"), or says "he" and "they"; and three of them
were called Barrow, so the face of one could stand on the screen under the name of another. Nothing here asks the network or a model.

A person is a dict of the plan with a 'name' ("Clyde Barrow", 'Marvin "Buck" Barrow'). A person's key is his surname, or his first name
and surname when somebody else of the story has the same surname.
"""
import re
import unicodedata

TITLES = frozenset('''captain capt doctor dr sergeant sgt sheriff deputy lieutenant lt colonel col major maj general gen mr mrs miss ms sir
lord lady father sister brother mother judge reverend rev king queen prince princess president chief detective inspector officer constable
professor prof private corporal cpl nurse saint st uncle aunt old young the group'''.split())
# A capital letter at the start of a sentence says nothing about these.
ORDINARY = frozenset('will mark hope rose grace art dawn summer grant bill chase rich miles guy king dean faith joy pat gene earl max'.split())
MONTHS = frozenset('may june april august'.split())
# First names, to tell a name from the end of a longer one: "Elizabeth Andrew Borden" is not Andrew Borden, she is Lizzie. No words that also
# stand before a name without being one (Will, Mark, June, Bill).
GIVEN = frozenset('''aaron abby abigail abraham ada adam adolph agnes albert alexander alfred alice allen amanda amelia amos amy andrew anna anne annie anthony
archibald arnold arthur barbara beatrice benjamin bernard bertha bessie beth betty blanche bonnie bridget carl carol caroline catherine cecil charles charlotte
christian christina christopher clara clarence claude clyde cora cornelius cynthia daniel david deborah dennis diana donald dora doris dorothy douglas edgar edith
edmund edna edward edwin eleanor elias elizabeth eliza ella ellen elmer elsie emily emma eric ernest esther ethel eugene eva evelyn fannie flora florence frances
francis frank franklin fred frederick george gerald gertrude gilbert gladys gloria harold harriet harry harvey hazel helen henrietta henry herbert herman horace
howard hugh ida irene isaac isabel isabella jack jacob james jane janet jean jennie jennifer jeremiah jesse jessie joan johanna john jonathan joseph josephine
joshua julia julian julius karen karl katherine kathleen kenneth laura lawrence leonard leroy leslie lester lewis lillian linda lizzie lloyd louis louisa louise
lucille lucy luther lydia mabel margaret maria marie marion martha martin mary matilda matthew maude maurice michael mildred minnie molly myrtle nancy nathan
nathaniel nellie nicholas nora norman oliver oscar otto patricia patrick paul pauline peter philip phoebe rachel ralph raymond rebecca richard robert roger roland
ronald rosa roy rudolph russell ruth samuel sarah sidney silas sophia stanley stella stephen steven susan sylvia theodore theresa thomas timothy tom victor
viola violet virginia wallace walter warren wesley wilbur wilhelm willard william willie winifred'''.split())
FORMS = tuple(frozenset(row.split()) for row in (
    'elizabeth lizzie lizzy liza eliza betty beth bessie', 'william billy willie', 'robert bob bobby', 'edward eddie ted ned', 'james jim jimmy', 'john jack johnny',
    'charles charlie chuck', 'richard dick', 'thomas tom tommy', 'margaret maggie peggy', 'katherine catherine kathryn kate katie kitty', 'abigail abby', 'michael mike',
    'joseph joe', 'samuel sam', 'benjamin ben', 'alexander alex', 'nicholas nick', 'anthony tony', 'andrew andy', 'daniel dan danny', 'david dave', 'frederick fred freddie',
    'albert bert', 'harold harry', 'henry harry hank', 'matthew matt', 'stephen steven steve', 'susan susie', 'helen nellie nell ellen', 'mary molly polly mamie',
    'sarah sally sadie', 'rebecca becky', 'jacob jake', 'lawrence larry', 'theodore teddy ted', 'walter walt', 'francis frank', 'jennifer jenny jennie', 'dorothy dottie'))
_HE, _SHE = re.compile(r"\b(?:he|him|his|himself)\b", re.I), re.compile(r"\b(?:she|her|hers|herself)\b", re.I)
_THEY = re.compile(r"\b(?:they|them|their|theirs|themselves|both of them|the two of them|together)\b", re.I)
# Somebody else came in: "they" are these now. "Six men are lying in the bushes. They've been there since the night before."
_OTHERS = re.compile(r"\b(?:(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|some|several|many|a few|\d+) (?:\w+ ){0,2}(?:men|women|people|officers?|boys|girls|"
                     r"soldiers|policemen|patrolmen|deputies|guards|agents|detectives|workers|farmers|cars|doctors)|(?:the )?(?:police|officers|guards|neighbou?rs|"
                     r"posse|deputies|soldiers|detectives|reporters|crowds?|jury|jurors|newspapers|doctors|prisoners|convicts)|people (?:come|came|say|said|think|thought))\b", re.I)
_KIN = {'she': r"(?:wife|sister|mother|daughter|girlfriend|girl|woman|widow|aunt|niece|waitress|mrs|miss)", 'he': r"(?:husband|brother|father|son|boyfriend|boy|man|uncle|nephew|mr)"}
BACK = 8           # So many lines later "he" may still be who was named last.
# What a photo is of, when it is not of the people its title names: their car, their grave, the men who hunted them.
NOT_ONE = re.compile(r"\b(?:posse|(?:death )?cars?|automobiles?|arsenal|ambush\w*|hideout|movie|film|posters?|apartment)\b", re.I)   # Titles that name somebody and show something else.
NOT_THEM = re.compile(r"\b(?:posse|sheriffs?|deput(?:y|ies)|officers?|police|museum|apartment|hideout|house|home|site|marker|memorial|monument|graves?|gravestones?|"
                      r"headstones?|tombs?|cemeter(?:y|ies)|funerals?|cars?|automobiles?|ford|arsenal|guns|weapons|posters?|logo|map|signature|letters?|census|"
                      r"where|(?:with|in|on) which|spades?|shovels?|trunk|cellar|rear of|view of|scene|bedroom|room|documents?|order|obituary|newspapers?|clippings?|movie|film|musical|play|actors?|trial|jury|statue|portrayed|cast|plaque)\b", re.I)


def fold(text) -> str:
    text = unicodedata.normalize('NFKD', str(text or ''))
    return ''.join(char for char in text if not unicodedata.combining(char)).casefold()


_HUMP = re.compile(r"(?<=[a-z\u00df-\u00ff])(?=[A-Z\u00c0-\u00de])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[a-z])(?=(?:1[5-9]|20)\d\d(?!\d))")
_KEPT = re.compile(r"\b(?:Mc|Mac|De|Di|Du|La|Le|Van|Von|Fitz|O')$")


def unglued(title: str) -> str:
    """"RedCrownBarrowHideout1933" -> "Red Crown Barrow Hideout 1933": a file name written without spaces. A word with one inner capital is a
    name (McDonald, LaSalle, YouTube) and stays."""
    def part(found: re.Match) -> str:
        word, out, last = found.group(0), [], 0
        cuts = [cut.start() for cut in _HUMP.finditer(word) if not _KEPT.search(word[last:cut.start()])]
        if len(cuts) < 2:
            return word
        for cut in cuts:
            out.append(word[last:cut])
            last = cut
        return ' '.join([*out, word[last:]])
    return re.sub(r"[^\W_]+", part, str(title or ''))


def says(text: str, call: str, twins=(), beside=(), own=()) -> bool:
    """A text (folded) says a first name that is a name's first one: "andrew" in "andrew borden", not in "elizabeth andrew borden". twins: the first
    names of the others with his surname ("Lizzie Andrew Borden" is Lizzie); beside: those of everybody else in the story ("Bonnie Clyde Barrow" is
    two people); own: his own other names."""
    for hit in re.finditer(rf'(?<![^\W_]){re.escape(call)}(?![^\W_])', text) if call else ():
        before = re.search(r"([^\W\d_]+)[ .]+$", text[:hit.start()])
        if not before or (word := before.group(1)) in own or word not in twins and (word in beside or word not in GIVEN):
            return True
    return False


def words_of(name: str) -> list[str]:
    return [word for word in re.findall(r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*", fold(name)) if len(word) > 1 or not word]


class Cast:
    """The people of one story."""

    def __init__(self, people) -> None:
        self.people, again = [], {}
        for person in people or ():
            name = str((person.get('name') if isinstance(person, dict) else person) or '').strip()
            words = [word for word in words_of(name) if word not in TITLES]
            if not words or isinstance(person, dict) and person.get('group'):
                continue
            nick = re.search(r"[\"\u201c'\u2018(]\s*([^\W\d_]{3,})\s*[\"\u201d'\u2019)]", name)
            first = words[0] if len(words) > 1 and len(words[0]) > 2 else ''
            letter = first[:1] or next(iter(re.findall(r'(?<![^\W_])([^\W\d_])(?![^\W_])', fold(name))), '')   # "W. D. Jones" is not Mary Jones.
            same = next((one for one in self.people if one['last'] == words[-1] and (first in one['words'] or one['first'] in words if first and one['first']
                                                                                   else not letter or not one['letter'] or letter == one['letter'])), None)
            if same:   # One man, listed twice: "Hatton" and "1st Lt William Hatton".
                again[name] = same
                same.update(first=same['first'] or first, words=list(dict.fromkeys([*same['words'], *words])), nick=same['nick'] or (fold(nick.group(1)) if nick else ''))
                continue
            self.people.append({'name': name, 'letter': letter, 'first': first, 'nick': fold(nick.group(1)) if nick else '', 'last': words[-1],
                                'words': words, 'side': next((side for side in ('victim', 'investigator', 'witness') if side in str(isinstance(person, dict) and person.get('role') or '').casefold()), '')})
        lasts = [person['last'] for person in self.people]
        calls = [word for person in self.people for word in {person['first'], person['nick']} if word]
        for person in self.people:
            person['alone'] = lasts.count(person['last']) == 1
            person['key'] = person['last'] if person['alone'] else f"{person['first'] or person['name'].casefold()} {person['last']}".strip()
            person['shared'] = not person['alone']
            person['called'] = [word for word in dict.fromkeys((person['first'], person['nick'])) if word and calls.count(word) == 1 and word not in lasts
                                and word not in MONTHS]
            twins = [other for other in self.people if other is not person and other['last'] == person['last']]
            near = {word for other in twins for word in (other['first'], other['nick']) if word}
            own = {word for word in (*person['words'], person['nick']) if word}
            person['forms'] = sorted({word for row in FORMS if person['first'] in row or person['nick'] and person['nick'] in row for word in row} - own - near)
            person['twins'] = sorted(near)
            person['beside'] = sorted({word for other in self.people if other['last'] != person['last'] for word in (other['first'], other['nick']) if word})
        self.by_name = {**{person['name']: person for person in self.people}, **again}

    def key(self, name: str) -> str:
        person = self.by_name.get(str(name).strip())
        return person['key'] if person else ''

    # ----- in a sentence -----

    def named(self, say: str) -> list[tuple[int, str, str]]:
        """[(where, the person's name, the word he is called by)] in the order they are said."""
        text, plain, out = str(say or ''), fold(say), []
        if len(plain) != len(text):
            text = plain   # Accents were folded away: the places would not agree.
        for person in self.people:
            full = person['first'] and re.search(rf"\b(?:{re.escape(person['first'])}|{re.escape(person['nick'] or person['first'])})\W+(?:\w+\W+){{0,2}}?({re.escape(person['last'])})\b", plain)
            if full:
                out.append((full.start(1), person['name'], person['last']))
                continue
            if person['alone'] and (hit := re.search(rf"\b{re.escape(person['last'])}\b", plain)):
                out.append((hit.start(), person['name'], person['last']))
                continue
            for word in person['called']:
                for hit in re.finditer(rf"(?<![\w'\u2019-]){re.escape(word)}(?=['\u2019]s\b|(?![\w'\u2019-]))", plain):
                    starts = not text[:hit.start()].strip() or text[:hit.start()].rstrip()[-1] in '.!?:"\u201c'
                    if text[hit.start()].isupper() and not (starts and word in ORDINARY):
                        out.append((hit.start(), person['name'], word))
                        break
                else:
                    continue
                break
        return sorted(out)

    def pronouns(self, says: list[str]) -> dict[str, str]:
        """{name: 'he' or 'she'}: what the script itself calls each of them right after the name."""
        score: dict[str, int] = {}
        who, left = None, 0
        for say in says:
            named = self.named(say)
            if len(named) == 1:
                who, left, part = named[0][1], 3, say[named[0][0]:]
            elif named:
                who, left, part = None, 0, ''
            else:
                part, left = say, left - 1
            if who and left > 0:
                score[who] = score.get(who, 0) + len(_HE.findall(part)) - len(_SHE.findall(part))
            for _, name, _ in named:   # "his wife Blanche", "Clyde's brother Buck".
                first = re.escape(self.by_name[name]['first'] or self.by_name[name]['last'])
                nick = re.escape(self.by_name[name]['nick'] or self.by_name[name]['first'] or self.by_name[name]['last'])
                for value, how in ((5, 'he'), (-5, 'she')):
                    if re.search(rf"\b{_KIN[how]}\W+(?:called |named )?(?:{first}|{nick})\b", fold(say)):
                        score[name] = score.get(name, 0) + value
        return {name: 'he' if value > 0 else 'she' for name, value in score.items() if value}

    def about(self, says: list[str], pictures: list[str] | None = None, topic: str = '') -> list[tuple[list[str], str]]:
        """For every sentence (the names of the people it is about, how it says so: 'named', 'picture', 'he', 'she', 'they' or ''). pictures: what is to
        be seen with each sentence; it may name them where the sentence does not. topic: the story's name; "they" are the people in it when nobody
        else came in. What is not certain stays empty: no picture is better than somebody else's."""
        gender, out = self.pronouns(says), []
        stars = [name for _, name, _ in self.named(topic)]
        seen: dict[str, int] = {}      # The last line that spoke of each of them.
        for number, say in enumerate(says):
            named = [name for _, name, _ in self.named(say)]
            how = 'named' if named else ''
            if not named and pictures and number < len(pictures):
                named = [name for _, name, _ in self.named(pictures[number])]
                how = 'picture' if named else ''
            if not named:
                near = sorted((line, name) for name, line in seen.items() if number - line <= BACK)
                said = [(hit.start(), word) for word, rule in (('he', _HE), ('she', _SHE)) if (hit := rule.search(say))]
                if said:
                    how = min(said)[1]
                    same = [row for row in near if gender.get(row[1]) == how]
                    others = sum(1 for value in gender.values() if value == how) > 1 or bool(same) and any(name not in gender and line >= same[-1][0] for line, name in near)
                    if same and (number - same[-1][0] <= 2 or not others):
                        named = [same[-1][1]]
                elif near and (hit := _THEY.search(say)) and not _OTHERS.search(' '.join([*says[near[-1][0]:number], say[:hit.start()]])):
                    how = 'they'
                    pair = [name for _, name in near[-2:]]
                    if (len(near) >= 2 and number - near[-1][0] <= 2 and len({self.by_name[name]['side'] for name in pair}) == 1   # Never the killer and his victim.
                            and near[-1][0] - near[-2][0] <= (0 if len(stars) >= 2 and set(pair) != set(stars) else 1)):
                        named = pair
                    elif len(stars) >= 2:
                        named = list(stars)
            for name in named:
                seen[name] = number
            out.append((named, how if named else ''))
        return out

    # ----- in a picture -----

    def full_name_in(self, title: str) -> list[str]:
        """The names of the people whose first name and surname are both in a title: "Clyde barrow grave" is of this story, whatever it shows."""
        plain = fold(unglued(title))
        words = set(words_of(plain))
        return [person['name'] for person in self.people if person['last'] in words and self._calls(plain, person)]

    @staticmethod
    def _calls(plain: str, person: dict) -> bool:
        """His first name, or a form of it, is said, and not as the middle of somebody else's."""
        return any(says(plain, word, person['twins'], person['beside'], (*person['words'], *person['forms'])) for word in (person['first'], person['nick'], *person['forms']) if word)

    def shown(self, title: str, categories=()) -> list[str]:
        """The names of the people a photo is of, by its title and by the categories that are a person's own. [] for their car, their grave or the
        men who hunted them."""
        title = unglued(title)
        if NOT_THEM.search(title):
            return []
        plain, out = fold(title), []
        calls = [word for person in self.people for word in person['called'] if len(word) > 3]
        for one in calls:   # "Bonnieclyde f"
            for two in calls:
                plain = re.sub(rf'(?<![^\W_]){one}{two}(?![^\W_])', f'{one} {two}', plain) if one != two else plain
        has = lambda word: bool(word) and bool(re.search(rf'(?<![^\W_]){re.escape(word)}(?![^\W_])', plain))  # noqa: E731
        for person in self.people:
            if has(person['last']) and (person['alone'] or self._calls(plain, person)) or any(says(plain, word, person['twins'], person['beside'], (*person['words'], *person['forms'])) for word in person['called']):
                out.append(person['name'])
        for category in categories or ():
            if NOT_THEM.search(str(category)) or re.search(r'\d', str(category)):
                continue
            words = words_of(category)
            for person in self.people:
                if person['name'] not in out and person['last'] in words and len(words) <= 4 and (person['first'] in words or person['nick'] and person['nick'] in words):
                    out.append(person['name'])
        return out

    def stranger(self, title: str, categories=()) -> str:
        """Somebody the story does not name, whose photo this is by its title and a category that is his ("W. D. Jones": "WDJonesAndGuns1933"), or ''."""
        title = fold(unglued(title))
        for category in categories or ():
            if not re.fullmatch(r"(?:[A-Z\u00c0-\u00de][\w.'\u2019-]*\s+){1,3}[A-Z\u00c0-\u00de][\w'\u2019-]+", str(category).strip()) or not re.search(r"(?:^|\s)[A-Z]\.(?:\s|$)", str(category)):
                continue   # Only a name with an initial in it is a person's for certain: "Red Crown Tavern" is written the same way.
            last = words_of(category)[-1]
            if len(last) > 3 and re.search(rf'\b{re.escape(last)}\b', title) and not any(person['last'] == last for person in self.people):
                return last
        return ''
