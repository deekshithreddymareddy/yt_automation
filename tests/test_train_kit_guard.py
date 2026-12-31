"""The fact guard of the training kit (tools/train/guard.py): a rewrite may change the words and never the facts."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools' / 'train'))

import guard

SCENE = ('On February 2, 1959, Igor Dyatlov pitched the tent at 5 p.m. on the slope. The nine hikers ate and did not light the stove. '
         '"We are going up tomorrow," Zina wrote in her diary. The temperature was about 25 degrees below zero.')
SAID = ("So on the second of February, 1959, Igor Dyatlov pitched the tent at five in the evening, right there on the slope. The nine hikers "
        "ate, and they didn't light the stove. \"We are going up tomorrow,\" Zina wrote in her diary. And it was about twenty-five degrees "
        'below zero.')


def chapters() -> list[str]:
    """Three-sentence pieces of the first real script the app wrote."""
    def texts(value):
        if isinstance(value, str):
            if len(value.split()) > 25:
                yield value
        elif isinstance(value, (dict, list)):
            for item in value.values() if isinstance(value, dict) else value:
                yield from texts(item)
    script = json.loads((HERE / 'fixtures' / 'flannan_script.json').read_text(encoding='utf-8'))
    pieces = []
    for text in dict.fromkeys(texts(script)):
        said = guard.sentences(text)
        pieces += [' '.join(said[i:i + 3]) for i in range(0, len(said), 3)]
    return list(dict.fromkeys(pieces))


class Passes(unittest.TestCase):
    def test_a_spoken_version_with_the_same_facts(self):
        self.assertEqual(guard.check(SCENE, SAID), [])

    def test_other_ways_of_saying_the_same_thing(self):
        for before, after in (
                ('Joseph Moore walked up to the lighthouse. He knocked on the door. Nobody answered.',
                 'So Joseph Moore walks up to the lighthouse and he knocks on the door, and nobody answers.'),
                ('He was 43 and married with four children.', 'He was forty-three, and he was married with four kids.'),
                ('At 6:40 a.m. the ship left. It carried 12 crew.', 'The ship left at six forty in the morning with twelve crew.'),
                ('"I saw nothing," said Moore.', 'Moore said, "I saw nothing."'),
                ('The door was not locked. He never went back.', "The door wasn't locked, and he never went back."),
                ('Nobody knows what happened to the men.', 'No one knows what happened to the men.'),
                ('In December 1900 the captain saw that the light was out.', 'So in December of nineteen hundred the captain saw the light was out.'),
                ('I am going to the house. I will be there at 5 am.', "I'm going to the house, and I'll be there at five in the morning."),
                ('It cost $500, about 30% of his pay.', 'It cost five hundred dollars, about thirty percent of his pay.')):
            with self.subTest(after):
                self.assertEqual(guard.check(before, after), [])

    def test_every_real_scene_equals_itself(self):
        for piece in chapters():
            with self.subTest(piece[:60]):
                self.assertEqual(guard.check(piece, piece), [])


class Refuses(unittest.TestCase):
    def wrong(self, after: str, about: str, before: str = SCENE):
        problems = guard.check(before, after)
        self.assertTrue(any(about in problem for problem in problems), f'{about!r} not in {problems}')

    def test_numbers_dates_and_units(self):
        self.wrong(SAID.replace('nine hikers', 'eight hikers'), 'number lost: 9')
        self.wrong(SAID.replace('1959', '1958'), 'number added: 1958')
        self.wrong(SAID.replace('second of February', 'second of March'), 'name lost: feb')
        self.wrong(SAID.replace('five in the evening', 'five'), 'p.m.')
        self.wrong('It was three hundred meters up.', 'unit of 300', 'It was 300 feet up.')
        self.wrong('A couple of men stood there.', 'number added: 2', 'Men stood there.')

    def test_numbers_that_change_places(self):
        before = 'Two men and three women went in.'
        self.wrong('Two women and three men went in.', 'now counts', before)
        self.wrong('Three women and two men went in.', 'another order', before)

    def test_names(self):
        self.wrong(SAID.replace('Zina', 'Lyuda'), 'name lost: zina')
        self.wrong(SAID + ' Semyon laughed.', 'name added: semyon')
        self.wrong('Igor called Zina from the tent.', 'changed places', 'Zina called Igor from the tent.')
        self.wrong('Then she left the hut.', '"she" was added', 'Then he left the hut.')

    def test_quotes(self):
        self.wrong(SAID.replace('going up', 'going down'), 'quote')
        self.wrong(SAID.replace('"', ''), 'quote')
        self.wrong('"I saw nothing," said MacArthur. Moore turned away.', 'another speaker', '"I saw nothing," said Moore. MacArthur turned away.')

    def test_every_not(self):
        self.wrong(SAID.replace("didn't light", 'lit'), '"not" count')
        self.wrong(SAID.replace("ate, and they didn't light the stove", "didn't eat, and they lit the stove"), 'something else')
        self.wrong('He went back, and the case never stayed open.', 'something else', 'He never went back. The case stayed open.')

    def test_a_guess_stays_a_guess(self):
        self.wrong('He thought the men were asleep.', 'a guess became a fact', 'He probably thought the men were asleep.')
        self.wrong('He must have thought the men were asleep.', 'a fact became a guess', 'He thought the men were asleep.')
        self.wrong(SAID.replace('about twenty', 'twenty'), 'rough figure')

    def test_facts_turned_round_with_the_same_words(self):
        """The review's cases: each kept every number and name, and each told something else."""
        for before, after in (
                ('The gate was open when he reached it.', 'So the gate was closed when he reached it.'),
                ('The lamp was lit before midnight.', 'The lamp was lit after midnight.'),
                ('He failed to light the lamp.', 'He got to light the lamp.'),
                ('He could hardly see the light.', 'He could see the light.'),
                ('They refused to leave the house.', 'They left the house.'),
                ('He did not lock the door of the shed.', 'He did not lock the gate of the shed.'),
                ('Moore walked ahead. Ritchie stayed with the boat.', 'Ritchie walked ahead. Moore stayed with the boat.'),
                ("Moore said, 'The fire is out.' Then he sat down.", "Moore said, 'The fire was out.' Then he sat down."),
                ("Moore said, 'The fire is out.' Then he sat down.", 'Moore said the fire is out. Then he sat down.'),
                ('He said the room was cold.', 'He said the kitchen was cold.'),
                ('He walked to the wall.', 'He walked to the wall with a rope.')):
            with self.subTest(after):
                self.assertTrue(guard.check(before, after))

    def test_marks_that_are_no_speech(self):
        said = "He didn't go to Jim's house, and the sailors' boat wasn't there."
        self.assertEqual(guard.quotes(said), [])
        self.assertEqual(guard.check(said, "So he didn't go to Jim's house, and the sailors' boat wasn't there."), [])

    def test_what_a_model_likes_to_add(self):
        self.wrong(SAID.replace('ate,', 'ate, scared,'), 'feeling added')
        self.wrong(SAID + ' Remember this.', 'banned phrase')
        self.wrong('# The slope\n' + SAID, 'headings')
        self.wrong(SAID + ' 他们', 'another alphabet')
        self.wrong('', 'empty')
        self.wrong('The door was locked from the inside, with a heavy brass chain and rusty padlock hanging beneath.', 'too many new words',
                   'The door was locked from the inside.')

    def test_what_a_model_likes_to_drop(self):
        self.wrong('Igor Dyatlov pitched the tent.', 'length')
        self.wrong('He opened the box.', '[pause]', '[pause] He opened the box.')

    def test_one_small_mistake_anywhere_in_a_real_script_is_caught(self):
        """Every figure, every "not" and every name in the real script is broken once; the guard may miss none."""
        tried = 0
        for text in chapters()[:60]:
            broken = [text[:m.start()] + str(int(m[0]) + 1) + text[m.end():] for m in re.finditer(r'\b\d+\b', text)]
            broken += [text[:m.start()] + 'eleven' + text[m.end():] for m in re.finditer(r'\b(?:two|three|four|five|six|seven|eight|nine|ten)\b', text)]
            broken += [text[:m.start()] + text[m.end():] for m in re.finditer(r"\bnot |\bnever ", text)]
            broken += [text[:m.end()] + ' not' + text[m.end():] for m in list(re.finditer(r'\b(?:was|were|had)\b(?! not)', text))[:2]]
            broken += [text[:m.start()] + 'Harold' + text[m.end():] for m in re.finditer(r'(?<=[a-z,] )[A-Z][a-z]{3,}\b', text)]
            for wrong in broken:
                tried += 1
                with self.subTest(wrong[:120]):
                    self.assertTrue(guard.check(text, wrong))
        self.assertGreater(tried, 150)


class Numbers(unittest.TestCase):
    def test_digits_and_words_are_one_figure(self):
        for text, value in (('nineteen fifty-nine', '1959'), ('nineteen oh five', '1905'), ('nineteen hundred', '1900'), ('forty thousand', '40000'),
                            ('2.5 million', '2500000'), ('two point seven one', '2.71'), ('June 22nd', '22'), ('the twenty-second of June', '22'),
                            ('the nineteen fifties', '1950s'), ('three hundred and forty two', '342'), ('1,701', '1701'), ('a dozen', '12'),
                            ('a four-wheeled car', '4')):
            with self.subTest(text):
                self.assertEqual([row[0] for row in guard.numbers(text)], [value])

    def test_two_figures_and_none(self):
        self.assertEqual([row[0] for row in guard.numbers('ten or fifteen men')], ['10', '15'])
        self.assertEqual([row[0] for row in guard.numbers('at ten oh five')], ['10', '5'])
        self.assertEqual(guard.numbers('at first one of them waited, and a second later he left'), [])


class Rewrite(unittest.TestCase):
    def test_a_good_answer_is_used(self):
        self.assertEqual(guard.rewrite(SCENE, lambda messages, attempt: SAID), {'text': SAID, 'used': True, 'problems': []})

    def test_a_second_try_then_the_scene_as_it_was(self):
        answers = [SAID.replace('nine', 'ten'), SAID]
        self.assertTrue(guard.rewrite(SCENE, lambda messages, attempt: answers[attempt])['used'])
        kept = guard.rewrite(SCENE, lambda messages, attempt: answers[0])
        self.assertEqual((kept['text'], kept['used']), (SCENE, False))
        self.assertIn('number lost: 9', kept['problems'])

    def test_a_dead_model_never_stops_a_video(self):
        def dead(messages, attempt):
            raise ConnectionError('off')
        self.assertEqual(guard.rewrite(SCENE, dead)['text'], SCENE)


if __name__ == '__main__':
    unittest.main()
