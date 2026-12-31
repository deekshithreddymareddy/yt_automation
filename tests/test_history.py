"""The global ledger of made videos (history.py) with fake scripts in a temporary folder: no network, no Claude.

The fake scripts are written the way the channel's narration reads (short sentences, names, figures said in
words), so the thresholds below are calibrated on text like the real thing:

  MARY_A / MARY_B       two different scripts on one case (the Mary Celeste): must be caught as the same case.
  MARY_A_REWORDED       MARY_A with a word or two changed in most sentences: must be caught as a copy.
  DEERING               another ghost-ship case (the Carroll A. Deering), same kind of story: must pass MARY_A.
  FLANNAN               a vanished-lighthouse-keepers case: must pass both ship cases.
  DYATLOV_REPEATING     says that the tent was cut from the inside three times: repeats_within must find it.
  MARY_SHORT / MARY_CHAPTER  a 60-second short and one chapter of a long video on the same case that borrows two of
                        its facts word for word: a warn (LONG_AFTER_SHORT), not a block.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import unittest.mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import history  # noqa: E402
from history import History  # noqa: E402

MARY_A = (
    "In December 1872, the crew of the Dei Gratia spotted a ship drifting between the Azores and Portugal. "
    "It was the Mary Celeste. Captain David Morehouse sent three men across. They found no one aboard. "
    "The lifeboat was gone. The cargo of seventeen hundred barrels of alcohol was almost untouched. "
    "There were six months of food and fresh water in the hold. Captain Benjamin Briggs, his wife Sarah, their "
    "two-year-old daughter Sophia and seven crewmen had simply vanished. The last entry in the log was dated "
    "November 25th, nine days earlier, and placed the ship near Santa Maria island. Nine of the barrels were later "
    "found empty. They were made of red oak, which leaks, not white oak. One theory says Briggs smelled alcohol "
    "fumes, feared an explosion, and ordered everyone into the lifeboat, tied to the ship by a single rope. If "
    "that rope snapped, the Mary Celeste sailed on without them. No trace of the ten people was ever found.")

MARY_B = (
    "Picture a ship with every sail set and nobody at the wheel. That is how the men of the Dei Gratia first saw "
    "the Mary Celeste, four hundred miles east of the Azores, on a grey afternoon in 1872. Benjamin Briggs was a "
    "careful captain, a teetotaller from Massachusetts, and he had brought his wife Sarah and little Sophia along "
    "for the voyage from New York to Genoa. Morehouse, the Dei Gratia's captain, knew Briggs personally. When his "
    "boarding party climbed over the rail, they found a sounding rod on deck, a pump taken apart, and the ship's "
    "papers missing, except the log. The galley was tidy. The sailors' oilskin boots were still in their quarters. "
    "Investigators at Gibraltar suspected mutiny, or even a plot between Briggs and Morehouse to claim salvage "
    "money. Neither theory ever held up. The most convincing explanation today is the simplest: a frightened "
    "captain, a leaking cargo of alcohol, and a lifeboat that drifted away into the Atlantic.")

MARY_A_REWORDED = (
    "In December 1872, the sailors of the Dei Gratia noticed a ship drifting between the Azores and Portugal. "
    "It was the Mary Celeste. Captain David Morehouse sent three of his men over. They found nobody aboard. "
    "The lifeboat was missing. The cargo of seventeen hundred barrels of alcohol was nearly untouched. "
    "There were six months of food and clean water in the hold. Captain Benjamin Briggs, his wife Sarah, their "
    "two-year-old girl Sophia and seven sailors had simply disappeared. The final entry in the log was dated "
    "November 25th, nine days before, and put the ship near Santa Maria island. Nine of those barrels were later "
    "found empty. They were built from red oak, which leaks, not white oak. One theory says Briggs smelled fumes "
    "from the alcohol, feared a blast, and ordered everybody into the lifeboat, tied to the ship by one single "
    "rope. If that rope broke, the Mary Celeste sailed on without them. No sign of the ten people was ever found.")

DEERING = (
    "On the morning of January 31st, 1921, a five-masted schooner ran aground on Diamond Shoals, off Cape "
    "Hatteras in North Carolina. Her name was the Carroll A. Deering. When the Coast Guard finally reached her, "
    "there was no one aboard. Food had been laid out in the galley as if for a meal. Two lifeboats were gone, and "
    "so was the ship's log. The captain, Willis Wormell, was an old and respected sailor who had taken the job "
    "after the first captain fell ill. Days before the wreck, the lightship keeper at Cape Lookout saw the Deering "
    "pass. A red-haired man on deck shouted that she had lost her anchors. The keeper noticed the crew milling "
    "around on the quarterdeck, where they had no business being. Theories ranged from pirates and rum runners to "
    "a mutiny led by the first mate, Charles McLellan. The FBI investigated. Five government departments looked "
    "into it. Not one of the eleven men was ever seen again.")

FLANNAN = (
    "In December 1900, a relief ship reached the Flannan Isles lighthouse, twenty miles west of Lewis in the Outer "
    "Hebrides. No flag was flying. No keeper came down to the landing. Joseph Moore, the relief keeper, climbed "
    "the steps on Eilean Mor and found the gate and the door closed, the beds unmade, and the clock in the kitchen "
    "stopped. Three men were missing: James Ducat, Thomas Marshall and Donald MacArthur. Two sets of oilskins were "
    "gone. The third still hung on its peg, which meant one man had gone outside in his shirt sleeves in the "
    "middle of a Scottish winter. Superintendent Robert Muirhead found ropes torn away and a crane damaged on the "
    "west landing, forty metres above the sea. His conclusion was that a huge wave had swept the men away. Later "
    "writers added a strange logbook full of tears and prayers. That logbook never existed. The real mystery is "
    "simpler and colder: three careful men broke the one rule they all knew.")

DYATLOV_REPEATING = (
    "In February 1959, nine hikers died on a mountain in the northern Urals. The place is now called Dyatlov "
    "Pass, after their leader, Igor Dyatlov. Searchers found their tent cut open from the inside. Nobody slashes "
    "their own tent in a blizzard unless something terrifies them. The hikers walked out into minus thirty "
    "degrees, most without boots. Some bodies were found near a cedar tree, others in a ravine. The tent had been "
    "cut open from the inside, with a knife, by the hikers themselves. Four of them had severe injuries, but no "
    "wounds on the skin. In 2019, Russian prosecutors reopened the case. They blamed a slab avalanche. Remember, "
    "the tent was cut open from the inside by the hikers. Minus thirty degrees, at night, in socks. Something "
    "made nine experienced hikers decide that the snow outside was safer than the tent.")

# Two explainers on one subject in different words, like the calf video the channel made three times.
CALF_A = (
    "Your calves are often called your second heart. Every time the calf muscle squeezes, it presses on the deep "
    "veins in your lower leg and pushes blood back up toward your heart. Tiny one-way valves inside those veins "
    "stop the blood from sliding back down. When you sit for hours, the calf pump goes quiet and blood pools in "
    "your ankles. That is why your feet swell on a long flight. A few calf raises every hour wake the pump up. "
    "Stand, rise onto your toes, hold for a second, and lower your heels slowly. Doctors suggest calf exercises "
    "for people with varicose veins, because a stronger calf muscle moves more blood with every step.")
CALF_B = (
    "Doctors call the calf muscle pump the body's second heart. Walking makes your calf muscles contract, and each "
    "squeeze pushes blood in the leg veins upward, against gravity, toward the heart. Valves in the veins close "
    "behind the blood so it cannot fall back. Sitting still for a long time switches the pump off, which is why "
    "ankles swell and legs feel heavy after a flight. Calf raises fix this. Lift your heels, pause at the top, and "
    "come down slowly, ten times an hour. Strong calves push more blood back to the heart with every step you take.")

# A 60-second short on the Mary Celeste, and one chapter of a later long video that borrows two of its facts.
MARY_SHORT = (
    "In December 1872 the Mary Celeste was found drifting between the Azores and Portugal with nobody aboard. "
    "The lifeboat was gone. The cargo of alcohol was almost untouched. Captain Benjamin Briggs, his wife Sarah and their "
    "daughter Sophia had vanished with seven crewmen. Nine of the barrels were empty. One theory says Briggs feared an "
    "explosion and ordered everyone into the lifeboat. The rope snapped. No trace of them was ever found.")
MARY_CHAPTER = (
    "It is the fifth of December, 1872, and the Dei Gratia is a few days out from New York. Her captain, David "
    "Morehouse, sees a sail on the horizon. The ship is yawing, sails half set, and nobody answers his hail. It is the "
    "Mary Celeste, found drifting between the Azores and Portugal with nobody aboard. Morehouse knows her captain, "
    "Benjamin Briggs, personally. They had dined together in New York only weeks before. Oliver Deveau rows across with "
    "two men. The hatches are open. There is water sloshing in the hold, three and a half feet of it, but the ship is "
    "sound. The lifeboat was gone. The cargo of alcohol was almost untouched, one thousand seven hundred barrels of it. "
    "In the captain's cabin, the bed is unmade and the outline of a child's body is pressed into it. Sarah Briggs had "
    "brought their daughter Sophia along. Of the ten people aboard, there is no sign at all.")
HINTER = (
    "On a cold March night in 1922, six people were killed on a remote farm in Bavaria. The farm was called "
    "Hinterkaifeck. Andreas Gruber had told neighbours he found footprints in the snow leading to his barn, but none "
    "leading away. He heard footsteps in the attic. A newspaper from Munich appeared that no one had bought. Days "
    "later, Andreas, his wife Cazilia, their widowed daughter Viktoria, her two children and the new maid Maria "
    "Baumgartner were found dead. Someone had stayed on the farm for days afterwards, feeding the cattle. Nobody was "
    "ever charged.")
HOSPITAL = (
    "Nobody goes into the old hospital on the hill after dark. My brother went in on a dare. He said the lights in the "
    "hallway came on one by one as he walked, and a wheelchair rolled out of a room by itself. At the end of the hall "
    "a nurse stood with her back to him, humming. When he called out, the humming stopped. He ran. The next morning "
    "he found a hospital bracelet around his wrist with his name on it, and a date. The date was tomorrow.")
OUTRO = ' Follow for more true stories that will keep you up at night, and tell me what you think happened.'

SCRIPTS = {'mary_a': MARY_A, 'mary_b': MARY_B, 'reworded': MARY_A_REWORDED, 'deering': DEERING,
           'flannan': FLANNAN, 'dyatlov': DYATLOV_REPEATING}


def run_of(run_id: str, script: str, *, kind: str = 'shorts', niche: str = 'true crime', topic: str = '',
           title: str = '', keyword: str = '', status: str = 'ready', idea: dict | None = None, **video) -> dict:
    """A saved run as autopilot.py writes it, with one video."""
    return {'id': run_id, 'kind': kind, 'niche': niche, 'status': status, 'created_at': f'2026-12-{len(run_id):02d}T10:00:00+00:00',
            'idea': idea, 'shorts': [{'index': 1, 'kind': 'long' if kind == 'long' else None, 'status': status,
                                       'topic': topic, 'title': title, 'keyword': keyword, 'script': script, **video}]}


MARY_TOPIC = ('The Mary Celeste: the ghost ship found drifting with no one aboard', 'The Ghost Ship Mary Celeste: 10 People Gone')
MARY_AGAIN = ('What really happened to the crew of the Mary Celeste in 1872', 'Mary Celeste Mystery: What Really Happened to the Crew?')
DEERING_TOPIC = ('The Carroll A. Deering, the ghost ship of the Outer Banks found with no crew in 1921',
                 'Carroll A. Deering: The Ghost Ship of Diamond Shoals')


def measures(new: str, old: str) -> dict:
    remembered = history.fingerprint(old)
    remembered['_grams'] = history.unpack(remembered['shingles'])
    return history.compare(history.fingerprint(new), history.grams(new), remembered)


class Calibration(unittest.TestCase):
    """The numbers the thresholds were chosen from (measured on these fakes and on the 9 real runs in
    outputs/autopilot, December 2026):

        5-gram copy share   reworded copy 0.41 | same case, new words 0.00 | different cases 0.00 | real same-subject
                            long scripts (the calf video made three times) 0.02-0.03 -> COPY_BLOCK 0.10
        names share         same case 0.67 (8 names) | different cases 0.00 | real different subjects <= 0.16 (3 names)
                            -> NAMES_BLOCK 0.40 with NAMES_MIN 4
        content cosine      same case (short fakes) 0.39-0.42, caught by names | real calf scripts 0.76-0.82 |
                            real different subjects <= 0.22 -> TERMS_BLOCK 0.50
        topic closeness     real calf topics 0.68-1.00 | Mary Celeste vs Carroll Deering 0.42 (higher than two Mary
                            Celeste topics, 0.35: closeness alone cannot find a case, the case keys do) -> TOPIC_BLOCK 0.55
                            measured without GENERIC words and years: 'axe murders in Iowa 1912' vs 'Hinterkaifeck
                            axe murders 1922' 0.50 (0.58 with them) | real calf repeat 0.67 (0.63 with them)
        copied sentences    a shared outro is 1 sentence (a fifth of a short's grams) | 30% of a short copied is 3-4
                            -> COPY_MIN_SENTENCES 3 | a long chapter borrowing two facts of a short is 2 -> warn
                            unless COPY_CROSS_SENTENCES 5
        near-copy count     30% of sentences copied with two words inserted each: copy 0.06, but 34 near-copies
                            -> block at NEAR_COPY_SHARE 15% of judged sentences, at least NEAR_COPY_MIN 3
    """

    def test_two_different_cases_pass(self):
        for name in ('deering', 'flannan', 'dyatlov'):
            found = measures(SCRIPTS[name], MARY_A)
            self.assertLess(found['copy'], history.COPY_BLOCK / 3, name)
            self.assertFalse(history.subject_same(found), (name, found))
        self.assertFalse(history.subject_same(measures(DEERING, FLANNAN)))

    def test_a_lightly_reworded_copy_fails(self):
        found = measures(MARY_A_REWORDED, MARY_A)
        self.assertGreaterEqual(found['copy'], history.COPY_BLOCK)
        self.assertGreater(found['copy'], 0.3)  # Far above the line: a heavier rewording is still caught.

    def test_two_scripts_on_one_case_fail_on_names_not_wording(self):
        found = measures(MARY_B, MARY_A)
        self.assertEqual(found['copy'], 0.0)
        self.assertTrue(history.subject_same(found))
        self.assertIn('briggs', found['shared_names'])
        self.assertIn('morehouse', found['shared_names'])

    def test_names_skip_words_that_only_start_sentences(self):
        found = history.names('Meanwhile the ship drifted. Nobody saw Briggs again. Meanwhile, Briggs was gone.')
        self.assertEqual(set(found), {'briggs'})


class CaseKeys(unittest.TestCase):
    def test_normalizer(self):
        cases = {
            'The Mystery of the Mary Celeste (1872)': 'mary celeste',
            "The Mary Celeste's disappearance": 'mary celeste',
            'Flannan Isles Lighthouse Keepers': 'flannan isle',
            'The Flannan Isles disappearance of 1900': 'flannan isle',
            'The Flannan Isle mystery': 'flannan isle',  # Five-letter words are stemmed too.
            "Napoleon's Height": 'napoleon height',
            'The Dyatlov Pass Incident': 'dyatlov pass',
            'The Unsolved Case of the Villisca Axe Murders': 'villisca axe',
            'What Really Happened at Dyatlov Pass in 1959?': 'dyatlov pass',
            'The true story of Velu Nachiyar': 'velu nachiyar',
            'The 18th-century curse of the Hope Diamond': 'hope diamond',
        }
        for raw, key in cases.items():
            self.assertEqual(history.case_key(raw), key, raw)

    def test_aliases_find_one_case_under_different_words(self):
        first = history.aliases(topic=MARY_TOPIC[0], title=MARY_TOPIC[1])
        second = history.aliases(topic="The red oak barrels theory of the Mary Celeste's abandonment",
                                 title='The Alcohol Theory That Explains the Mary Celeste')
        self.assertEqual(history.same_case(first, second), 'mary celeste')
        flannan = history.aliases(topic='The Flannan Isles lighthouse keepers who vanished in December 1900')
        eilean = history.aliases(topic='The disappearance of the three lighthouse keepers on Eilean Mor, Flannan Isles',
                                 keyword='Flannan Isles Lighthouse')
        self.assertEqual(history.same_case(flannan, eilean), 'flannan isle')

    def test_aliases_keep_different_subjects_apart(self):
        deering = history.aliases(topic=DEERING_TOPIC[0], title=DEERING_TOPIC[1])
        self.assertEqual(history.same_case(history.aliases(topic=MARY_TOPIC[0], title=MARY_TOPIC[1]), deering), '')
        height = history.aliases(topic="Napoleon's real height and how unit confusion shrank him",
                                 title="Napoleon's Height: How a 200-Year Myth Shrank Him", keyword='Napoleon height')
        exile = history.aliases(topic="Napoleon's exile on Saint Helena and his last six years",
                                title="Napoleon on Saint Helena: The Emperor's Last Prison")
        self.assertEqual(history.same_case(height, exile), '')  # One man, two subjects: both may be made.
        velu = history.aliases(topic='The true story of Velu Nachiyar, the queen of Sivaganga in South India',
                               title='Velu Nachiyar: The Queen Who Fought the East India Company', keyword='Velu Nachiyar')
        self.assertNotIn('south india', velu)  # A setting is not the case: a later South India video stays free.

    def test_the_niche_is_never_a_key(self):
        self.assertEqual(history.aliases(keyword='history facts', niche='History Facts'), [])


class Ledger(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.book = History(self.root / 'history', self.root / 'autopilot', sleep=lambda _: None)

    def tearDown(self):
        self.temp.cleanup()

    def add(self, run_id, script, **fields):
        return self.book.record(run_of(run_id, script, **fields))

    def mary(self, run_id='mary1', kind='shorts', niche='true crime'):
        return self.add(run_id, MARY_A, kind=kind, niche=niche, topic=MARY_TOPIC[0], title=MARY_TOPIC[1],
                        keyword='Mary Celeste')

    # ----- record --------------------------------------------------------------------------------------------

    def test_record_keeps_a_compact_fingerprint_not_the_script(self):
        written = self.mary()
        self.assertEqual(len(written), 1)
        row = written[0]
        self.assertEqual((row['kind'], row['niche'], row['genre'], row['entity']), ('short', 'true crime', 'fear', 'mary celeste'))
        saved = (self.root / 'history' / 'videos' / 'mary1-1.json').read_text(encoding='utf-8')
        self.assertNotIn('seventeen hundred barrels', saved)  # The script itself is not copied into the ledger.
        self.assertLess(len(saved), 4 * len(MARY_A))
        self.assertEqual(json.loads(saved)['shingles'], history.pack(history.grams(MARY_A))[0])

    def test_a_failed_video_is_not_remembered(self):
        self.assertEqual(self.add('broken', MARY_A, status='error'), [])
        self.assertEqual(self.book.records(), [])

    def test_a_fear_ideas_article_is_its_case_key(self):
        self.add('deer', DEERING, idea={'wiki_title': 'Carroll A. Deering'}, topic='A schooner found empty off Cape Hatteras')
        self.assertEqual(self.book.records()[0]['entity'], 'carroll deering')

    def test_backfill_reads_every_saved_run_once(self):
        runs = self.root / 'autopilot'
        saved = {'old': run_of('old', FLANNAN, kind=None, topic='The Flannan Isles lighthouse keepers'),
                 'long': run_of('long', '', kind='long', topic='Dyatlov Pass incident', keyword='Dyatlov Pass'),
                 'failed': run_of('failed', DEERING, status='error'),
                 'short': run_of('short', MARY_A, topic=MARY_TOPIC[0])}
        for run_id, run in saved.items():
            (runs / run_id).mkdir(parents=True)
            (runs / run_id / 'run.json').write_text(json.dumps(run), encoding='utf-8')
        # An old long run kept its narration only in the captions.
        (runs / 'long' / 'captions1.srt').write_text(
            '1\n00:00:00,000 --> 00:00:03,000\n' + DYATLOV_REPEATING.replace('. ', '.\n\n2\n00:00:03,000 --> 00:00:06,000\n', 1),
            encoding='utf-8')
        (runs / 'topics').mkdir()  # topicbank's folder: no run.json, skipped.
        self.assertEqual(self.book.backfill(), 3)
        self.assertEqual(self.book.backfill(), 0)
        self.assertEqual(self.book.backfill(force=True), 0)  # Known videos are not written again.
        kinds = {record['run_id']: record['kind'] for record in self.book.records()}
        self.assertEqual(kinds, {'old': 'short', 'long': 'long', 'short': 'short'})
        long = next(record for record in self.book.records() if record['run_id'] == 'long')
        self.assertGreater(long['words'], 100)
        self.assertFalse(self.book.check_script(DYATLOV_REPEATING, 'long')['ok'])

    def test_two_runs_finishing_at_once_both_land(self):
        barrier = threading.Barrier(8)

        def finish(number):
            barrier.wait()
            self.add(f'run{number % 4}', SCRIPTS[list(SCRIPTS)[number % 4]], topic=f'Topic {number % 4}')

        threads = [threading.Thread(target=finish, args=(number,)) for number in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(record['run_id'] for record in self.book.records()), ['run0', 'run1', 'run2', 'run3'])
        self.assertEqual(list((self.root / 'history' / 'videos').glob('.history-*')), [])  # No temp file left.

    def test_a_broken_file_is_skipped(self):
        self.mary()
        (self.root / 'history' / 'videos' / 'half.json').write_text('{"key": "half", "shin', encoding='utf-8')
        self.assertEqual([record['run_id'] for record in self.book.records()], ['mary1'])

    # ----- check_topic ------------------------------------------------------------------------------------

    def test_the_same_case_in_another_niche_is_blocked(self):
        self.mary(niche='true crime')
        found = self.book.check_topic(*MARY_AGAIN, 'short', niche='ghost stories')
        self.assertEqual(found['verdict'], 'block')
        self.assertFalse(found['ok'])
        self.assertIn('mary celeste', found['reason'])
        self.assertEqual(found['closest']['run_id'], 'mary1')

    def test_another_case_of_the_same_kind_is_allowed(self):
        self.mary()
        found = self.book.check_topic(*DEERING_TOPIC, 'short', niche='true crime')
        self.assertTrue(found['ok'], found['reason'])
        self.assertEqual(found['entity'], 'carroll deering')

    def test_kinds(self):
        self.mary(kind='long', run_id='longmary')
        short = self.book.check_topic(*MARY_AGAIN, 'short')
        self.assertEqual(short['verdict'], 'block')  # A short about a long video's case is a repeat...
        teaser = self.book.check_topic(*MARY_AGAIN, 'short', teaser_of='longmary')
        self.assertEqual(teaser['verdict'], 'pass')  # ...unless it is marked as that video's teaser.
        self.assertIn('teaser', teaser['reason'])
        other = History(self.root / 'other', self.root / 'autopilot')
        other.record(run_of('shortmary', MARY_A, topic=MARY_TOPIC[0], title=MARY_TOPIC[1]))
        longer = other.check_topic(*MARY_AGAIN, 'long')
        self.assertEqual(longer['verdict'], history.LONG_AFTER_SHORT)  # The full story after a 60-second short.
        self.assertTrue(longer['ok'])

    def test_a_topic_that_reads_the_same_is_blocked_without_a_case_key(self):
        self.add('money', 'x', niche='personal finance', topic='How compound interest grows your savings over time in plain numbers',
                 title='How Compound Interest Grows Your Savings Over Time')
        topic, title = 'How compound interest grows savings over time with real numbers', 'How Compound Interest Grows Your Savings Every Year'
        self.assertEqual(history.aliases(topic=topic, title=title), [])  # Nothing here names a case...
        found = self.book.check_topic(topic, title, 'short')
        self.assertEqual(found['verdict'], 'block')  # ...but it reads like the earlier video.
        self.assertIn('reads like', found['reason'])
        self.assertTrue(self.book.check_topic('Why your phone battery dies faster in the cold', '', 'short')['ok'])

    def test_a_case_key_also_catches_a_reworded_headline(self):
        self.add('walk', 'x', niche='fitness tips', topic='Why a short walk after big holiday meals is a simple, effective habit',
                 title='Why a walk after eating is the best holiday habit', keyword='walk after eating')
        found = self.book.check_topic('Walking after dinner and blood sugar', 'A Walk After Eating: Why It Works', 'short')
        self.assertEqual(found['verdict'], 'block')
        self.assertIn('walk eating', found['reason'])

    def test_its_own_run_is_left_out(self):
        self.mary()
        self.assertTrue(self.book.check_topic(*MARY_TOPIC, 'short', exclude_run='mary1')['ok'])

    # ----- check_script -----------------------------------------------------------------------------------

    def test_a_reworded_copy_is_blocked_and_its_sentences_named(self):
        self.mary()
        found = self.book.check_script(MARY_A_REWORDED, 'short')
        self.assertEqual(found['verdict'], 'block')
        self.assertIn('wording', found['reason'])
        self.assertEqual(found['closest']['run_id'], 'mary1')
        copied = {row['sentence'] for row in found['near_copies']}
        self.assertEqual(len(copied), 9)  # Of 14 sentences; the other five are too short to say (under 4 content words).
        self.assertIn('If that rope broke, the Mary Celeste sailed on without them.', copied)
        self.assertIn('No sign of the ten people was ever found.', copied)
        self.assertNotIn('Nine of those barrels were later found empty.', copied)  # 'barrel found empty': too short.
        row = next(row for row in found['near_copies'] if row['sentence'].startswith('If that rope'))
        self.assertEqual((row['run_id'], row['past_number']), ('mary1', 13))

    def test_the_same_case_told_again_is_blocked(self):
        self.mary()
        found = self.book.check_script(MARY_B, 'short')
        self.assertEqual(found['verdict'], 'block')
        self.assertIn('same story', found['reason'])
        self.assertIn('briggs', found['reason'])
        self.assertEqual(found['near_copies'], [])

    def test_a_different_case_passes(self):
        self.mary()
        for name in ('deering', 'flannan', 'dyatlov'):
            found = self.book.check_script(SCRIPTS[name], 'short')
            self.assertEqual(found['verdict'], 'pass', (name, found['reason']))
            self.assertEqual(found['near_copies'], [])

    def test_one_copied_sentence_warns_and_is_named(self):
        self.mary()
        borrowed = FLANNAN + ' One theory says Briggs smelled alcohol fumes, feared an explosion, and ordered everyone into the lifeboat.'
        found = self.book.check_script(borrowed, 'short')
        self.assertEqual(found['verdict'], 'warn')
        self.assertTrue(found['ok'])
        self.assertEqual(len(found['near_copies']), 1)

    def test_a_teaser_may_share_its_long_videos_words(self):
        self.mary(kind='long', run_id='longmary')
        self.assertFalse(self.book.check_script(MARY_A_REWORDED, 'short')['ok'])
        self.assertTrue(self.book.check_script(MARY_A_REWORDED, 'short', teaser_of='longmary')['ok'])

    def test_a_long_video_after_a_short_on_one_case_warns(self):
        self.mary()
        found = self.book.check_script(MARY_B, 'long')
        self.assertEqual(found['verdict'], 'warn')

    def test_the_same_subject_in_new_words_names_its_shared_words(self):
        self.add('calf', CALF_A, kind='long', niche='fitness tips')
        found = self.book.check_script(CALF_B, 'long')
        self.assertEqual(found['verdict'], 'block', found['measures'])
        self.assertIn('the same words', found['reason'])
        self.assertIn('calf', found['reason'])

    def test_two_shorts_of_one_batch_are_checked_against_each_other(self):
        batch = [{'topic': MARY_TOPIC[0], 'title': MARY_TOPIC[1], 'script': MARY_A, 'kind': 'short'}]
        topic = self.book.check_topic(*MARY_AGAIN, 'short', also=batch)
        self.assertEqual(topic['verdict'], 'block')
        self.assertIn('this run', topic['reason'])
        self.assertFalse(self.book.check_script(MARY_A_REWORDED, 'short', also=batch)['ok'])
        self.assertTrue(self.book.check_script(DEERING, 'short', also=batch)['ok'])
        self.assertEqual(self.book.records(), [])  # A draft is never written.

    def test_made_rows_cross_every_niche(self):
        self.mary(niche='true crime')
        self.add('deer', DEERING, niche='ghost stories', topic=DEERING_TOPIC[0], title=DEERING_TOPIC[1])
        self.add('calf', CALF_A, niche='fitness tips', topic='The calf muscle pump', title='Your Second Heart')
        self.assertEqual(len(self.book.made_rows()), 3)
        fear = self.book.made_rows(genre='fear')
        self.assertEqual(len(fear), 2)  # True crime and ghost stories: one list, whatever the niche.
        self.assertFalse(any('calf' in row for row in fear))

    def test_a_sampled_fingerprint_still_finds_a_copy(self):
        long_text = ' '.join(f'{text} Chapter {number} ends here.' for number in range(12) for text in (FLANNAN, DEERING))
        with unittest.mock.patch.object(history, 'MAX_SHINGLES', 300):
            self.add('big', long_text, kind='long')
            record = self.book.records()[0]
            self.assertTrue(record['capped'])
            self.assertEqual(record['_grams'].size, 300)
            self.assertFalse(self.book.check_script(long_text, 'long')['ok'])
            self.assertTrue(self.book.check_script(MARY_A, 'long')['ok'])


class RepeatsWithin(unittest.TestCase):
    def test_a_fact_told_three_times_is_found(self):
        pairs = {(row['first'], row['second']): row for row in history.repeats_within(DYATLOV_REPEATING)}
        self.assertTrue({(3, 7), (3, 11), (7, 11)} <= set(pairs))  # 'the tent was cut open from the inside'
        self.assertIn((5, 12), pairs)  # 'minus thirty degrees' twice.
        self.assertIn('30', pairs[(5, 12)]['reason'])
        self.assertTrue(all(row['reason'].startswith('Sentences ') for row in pairs.values()))

    def test_scripts_that_never_repeat_have_no_pairs(self):
        for name in ('mary_a', 'mary_b', 'reworded', 'deering', 'flannan'):
            self.assertEqual(history.repeats_within(SCRIPTS[name]), [], name)

    def test_a_specific_figure_explained_twice(self):
        text = ('A French pouce was about two point seven one centimetres. Napoleon was measured in 1821. '
                'Later the myth grew. One old pouce measured 2.71 centimeters, longer than an inch.')
        pairs = history.repeats_within(text)
        self.assertEqual([(row['first'], row['second']) for row in pairs], [(1, 4)])
        self.assertIn('2.71', pairs[0]['reason'])

    def test_figures(self):
        self.assertEqual(history.figures('about two point seven one centimetres'), {'2.71'})
        self.assertEqual(history.figures('In eighteen seventy-two, 1,701 barrels'), {'1872', '1701'})
        self.assertEqual(history.figures('He stood five foot seven'), set())  # Small numbers say nothing alone.

    def test_sentences_keep_abbreviations_and_decimals(self):
        self.assertEqual(history.sentences('Dr. Briggs left St. Helena. It was 2.5 miles away! Then?'),
                         ['Dr. Briggs left St. Helena.', 'It was 2.5 miles away!', 'Then?'])


class ReviewFixes(unittest.TestCase):
    """The cases a review of the ledger found, each one fixed here."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.waits = []
        self.book = History(self.root / 'history', self.root / 'autopilot', sleep=self.waits.append)

    def tearDown(self):
        self.temp.cleanup()

    def add(self, run_id, script, **fields):
        return self.book.record(run_of(run_id, script, **fields))

    def file(self, name='mary1-1.json') -> Path:
        return self.root / 'history' / 'videos' / name

    # ----- topics: closeness without the genre's dress (bug 1) ------------------------------------------------

    def test_a_different_case_told_in_the_same_genre_words_is_not_blocked(self):
        self.add('hk', HINTER, kind='long', topic='Hinterkaifeck axe murders 1922',
                 title='Hinterkaifeck: The Farm Where the Killer Stayed', keyword='Hinterkaifeck murders')
        for title in ('The Axe Murders in Iowa', ''):  # The idea-skip step passes no title.
            for kind in ('long', 'short'):
                found = self.book.check_topic('axe murders in Iowa 1912', title, kind, niche='true crime')
                self.assertTrue(found['ok'], (title, kind, found['reason']))
        self.assertTrue(self.book.check_topic('Villisca axe murders 1912', 'Villisca Axe Murders', 'long',
                                              niche='true crime')['ok'])

    def test_an_explainer_that_reads_the_same_is_still_blocked(self):
        # The real calf video, made three times: only closeness catches this headline.
        self.add('calf', CALF_A, kind='long', niche='fitness tips',
                 topic="The calf muscle pump: why calves are called your 'second heart', what calf raises can do",
                 title='Calf Raises Benefits: Why Your Calves Are a Second Heart', keyword='calf raises benefits')
        found = self.book.check_topic('Why your calves are called a second heart', '', 'long', niche='fitness tips')
        self.assertEqual(found['verdict'], 'block', found['reason'])

    # ----- topics: keys made of common nouns (bug 5) and keys that missed (bug 6) ------------------------------

    def test_two_made_up_stories_with_a_common_title_only_warn(self):
        self.add('hosp', HOSPITAL, niche='scary stories', topic='The Abandoned Hospital', title='The Abandoned Hospital')
        found = self.book.check_topic('The Abandoned Hospital in Detroit', 'The Abandoned Hospital in Detroit', 'short',
                                      niche='scary stories', keyword='Abandoned Hospital in Detroit')
        self.assertEqual(found['verdict'], 'warn', found['reason'])
        # The same key exactly is still one video made twice, whatever the words around it.
        again = self.book.check_topic('The Abandoned Hospital', '', 'short', niche='scary stories')
        self.assertEqual(again['verdict'], 'block')

    def test_the_required_case_still_blocks_without_a_keyword(self):
        self.add('mary1', MARY_A, niche='ghost stories', topic='The Mary Celeste', title='The Mary Celeste')
        topic = 'Mystery of the Mary Celeste ghost ship 1872'
        self.assertEqual(self.book.check_topic(topic, '', 'short', niche='true crime')['verdict'], 'block')
        self.assertEqual(self.book.check_topic(topic, '', 'long', niche='true crime')['verdict'], 'warn')

    def test_a_name_spelled_with_or_without_s_is_one_case(self):
        self.add('fl', FLANNAN, topic='Flannan Isles lighthouse keepers', title='Flannan Isles Lighthouse Keepers')
        found = self.book.check_topic('The Flannan Isle mystery', '', 'short', niche='ghost stories')
        self.assertEqual(found['verdict'], 'block')
        self.assertIn('flannan isle', found['reason'])

    def test_a_record_saved_with_the_old_stemming_still_matches(self):
        self.add('fl', FLANNAN, topic='Flannan Isles lighthouse keepers')
        path = self.file('fl-1.json')
        saved = json.loads(path.read_text(encoding='utf-8'))
        saved.update(aliases=['flannan isles'], entity='flannan isles')
        saved.pop('sure', None)
        path.write_text(json.dumps(saved), encoding='utf-8')
        self.assertFalse(self.book.check_topic('The Flannan Isle mystery', '', 'short')['ok'])

    def test_a_one_word_keyword_matches_a_longer_name(self):
        self.add('hk', HINTER, topic='Six dead on a Bavarian farm', title='Six Dead', keyword='Hinterkaifeck')
        found = self.book.check_topic('Hinterkaifeck farm', 'Hinterkaifeck Farm', 'short', niche='true crime',
                                      keyword='Hinterkaifeck farm')
        self.assertEqual(found['verdict'], 'block')
        self.assertIn('hinterkaifeck', found['reason'])

    # ----- scripts: one shared line is not a copy, a long may borrow a little (bug 4) -------------------------

    def test_a_long_chapter_borrowing_two_facts_of_a_short_warns(self):
        self.add('ms', MARY_SHORT, niche='ghost stories', topic='The Mary Celeste', keyword='Mary Celeste')
        found = self.book.check_script(MARY_CHAPTER, 'long')
        self.assertEqual(found['verdict'], 'warn', found['reason'])
        self.assertTrue(found['ok'])
        self.assertGreater(found['measures']['copy'], history.COPY_BLOCK)  # The old rule blocked this as a copy.
        self.assertLess(found['measures']['copied_lines'], history.COPY_MIN_SENTENCES)
        self.assertNotIn('copy', found['reason'])

    def test_a_long_video_that_copies_a_whole_short_is_blocked(self):
        self.add('mary1', MARY_A, topic=MARY_TOPIC[0])
        found = self.book.check_script(' '.join((FLANNAN, MARY_A, DEERING)), 'long')
        self.assertEqual(found['verdict'], 'block', found['reason'])

    def test_two_shorts_that_share_only_an_outro_warn(self):
        self.add('deer', DEERING + OUTRO, topic=DEERING_TOPIC[0])
        found = self.book.check_script(FLANNAN + OUTRO, 'short')
        self.assertEqual(found['verdict'], 'warn', found['reason'])
        self.assertEqual(len(found['near_copies']), 1)

    def test_thirty_percent_of_a_short_copied_is_blocked(self):
        self.add('mary1', MARY_A, topic=MARY_TOPIC[0])
        mine, theirs = history.sentences(DEERING), history.sentences(MARY_A)
        for slot, pick in ((1, 1), (4, 6), (8, 12), (11, 13)):  # 4 of 13 sentences.
            mine[slot] = theirs[pick]
        found = self.book.check_script(' '.join(mine), 'short')
        self.assertEqual(found['verdict'], 'block', found['reason'])

    def test_sentences_reworded_by_inserted_words_are_counted(self):
        # No names to catch it, and a word inserted every few words leaves no 6-word run (no shared 5-grams).
        self.add('calf', CALF_A, niche='fitness tips', topic='Your second heart')
        mine, theirs = history.sentences(DEERING), history.sentences(CALF_A)
        for slot, pick in ((2, 1), (5, 2), (8, 3), (10, 7)):
            said = theirs[pick].split()
            mine[slot] = ' '.join(word + (' so' if place % 4 == 3 else '') for place, word in enumerate(said))
        found = self.book.check_script(' '.join(mine), 'short')
        self.assertLess(found['measures']['copied_lines'], history.COPY_MIN_SENTENCES)
        self.assertEqual(found['verdict'], 'block', found['reason'])
        self.assertIn('reworded', found['reason'])

    # ----- storage: concurrent readers and writers (bugs 2 and 3) --------------------------------------------

    def test_a_record_being_replaced_is_not_forgotten(self):
        self.add('mary1', MARY_A, topic=MARY_TOPIC[0], title=MARY_TOPIC[1], keyword='Mary Celeste')
        self.assertEqual(len(self.book.records()), 1)
        self.add('mary1', MARY_A, topic=MARY_TOPIC[0], title=MARY_TOPIC[1], keyword='Mary Celeste')  # Re-recorded.
        for path in self.book.videos.glob('*.json'):  # Two writes in one clock tick share a time: make it a later one.
            changed = path.stat().st_mtime_ns + 1_000_000_000
            history.os.utime(path, ns=(changed, changed))
        refused = PermissionError(13, 'The process cannot access the file')
        with unittest.mock.patch.object(Path, 'read_text', side_effect=refused):
            self.assertEqual([record['run_id'] for record in self.book.records()], ['mary1'])
            self.assertEqual(self.book.check_topic(*MARY_AGAIN, 'short')['verdict'], 'block')
        self.assertTrue(self.waits)  # It tried again before keeping the old copy.

    def test_a_read_refused_once_is_tried_again(self):
        self.add('mary1', MARY_A, topic=MARY_TOPIC[0])
        real = Path.read_text
        calls = []

        def flaky(path, *args, **kwargs):
            calls.append(path)
            if len(calls) == 1:
                raise PermissionError(13, 'busy')
            return real(path, *args, **kwargs)

        with unittest.mock.patch.object(Path, 'read_text', flaky):
            self.assertEqual(len(self.book.records()), 1)
        self.assertEqual(len(calls), 2)

    def test_a_write_waits_out_a_long_lock(self):
        real = history.os.replace
        refusals = []

        def busy(source, target):
            if len(refusals) < 9:  # More than the 6 tries there used to be.
                refusals.append(target)
                raise PermissionError(5, 'Access is denied')
            return real(source, target)

        with unittest.mock.patch.object(history.os, 'replace', busy):
            self.assertEqual(len(self.add('mary1', MARY_A, topic=MARY_TOPIC[0])), 1)
        self.assertTrue(self.file().is_file())
        self.assertEqual(list(self.file().parent.glob('.history-*')), [])

    def test_a_write_that_never_gets_through_keeps_the_old_file(self):
        self.add('mary1', MARY_A, topic=MARY_TOPIC[0])
        before = self.file().read_text(encoding='utf-8')
        with unittest.mock.patch.object(history.os, 'replace', side_effect=PermissionError(5, 'Access is denied')):
            with self.assertRaises(PermissionError):
                self.add('mary1', MARY_B, topic=MARY_TOPIC[0])
        self.assertEqual(self.file().read_text(encoding='utf-8'), before)
        self.assertEqual(len(self.waits), history.WRITE_TRIES - 1)
        self.assertEqual(list(self.file().parent.glob('.history-*')), [])

    # ----- backfill and broken files (bugs 7 and 8) ------------------------------------------------------------

    def test_backfill_keeps_an_old_video_without_an_index(self):
        run = {'id': 'oldrun', 'niche': 'scary', 'shorts': [{'status': 'ready', 'topic': 'The Mary Celeste',
                                                             'title': 'The Mary Celeste', 'script': MARY_A}]}
        (self.root / 'autopilot' / 'oldrun').mkdir(parents=True)
        (self.root / 'autopilot' / 'oldrun' / 'run.json').write_text(json.dumps(run), encoding='utf-8')
        self.assertEqual(self.book.backfill(), 1)
        self.assertEqual(self.book.records()[0]['key'], 'oldrun-1')

    def test_a_hand_edited_record_cannot_disable_the_ledger(self):
        self.add('mary1', MARY_A, topic=MARY_TOPIC[0], title=MARY_TOPIC[1], keyword='Mary Celeste')
        self.add('deer', DEERING, topic=DEERING_TOPIC[0], title=DEERING_TOPIC[1])
        path = self.file('deer-1.json')
        saved = json.loads(path.read_text(encoding='utf-8'))
        saved.update(at=5, names=['deering'], terms=[1, 2], aliases='carroll deering', kind=None)
        path.write_text(json.dumps(saved), encoding='utf-8')
        mary = self.file()
        mary.write_text('\ufeff' + mary.read_text(encoding='utf-8'), encoding='utf-8')  # Saved again in Notepad.
        self.assertEqual(len(self.book.records()), 2)
        self.assertEqual(self.book.check_topic(*MARY_AGAIN, 'short')['verdict'], 'block')
        self.assertFalse(self.book.check_script(MARY_A_REWORDED, 'short')['ok'])
        self.assertTrue(self.book.check_script(FLANNAN, 'short')['ok'])


class SameCase(unittest.TestCase):
    def test_name_words_come_from_sentence_case_only(self):
        self.assertEqual(history.name_words('Mystery of the Mary Celeste ghost ship 1872'), {'mary', 'celeste'})
        self.assertEqual(history.name_words('The Abandoned Hospital in Detroit'), set())  # Title Case says nothing.
        self.assertEqual(history.name_words('Abandoned hospital stories from Detroit'), {'detroit'})  # Not word one.

    def test_fear_partial_keys_need_a_name_word(self):
        self.assertEqual(history.same_case(['abandoned hospital'], ['abandoned hospital detroit'], names=set()), '')
        self.assertEqual(history.same_case(['villisca axe'], ['villisca axe house'], names={'villisca'}), 'villisca axe')
        self.assertEqual(history.same_case(['mary celeste'], ['mary celeste ship']), 'mary celeste')  # Explainers.

    def test_a_one_word_plan_key_matches_only_in_fear_stories(self):
        self.assertEqual(history.same_case(['hinterkaifeck farm'], ['hinterkaifeck'], sure={'hinterkaifeck'},
                                           names=set()), 'hinterkaifeck')
        self.assertEqual(history.same_case(['budgeting student'], ['budgeting'], sure={'budgeting'}), '')


class RepeatsAcrossChapters(unittest.TestCase):
    def test_a_chapter_is_checked_against_the_chapters_before_it(self):
        before = ('A French pouce was about two point seven one centimetres. Napoleon was measured in 1821. '
                  'He was measured again in 1821 by the same doctor in much the same words.')
        chapter = 'Later the myth grew. One old pouce measured 2.71 centimeters, longer than an inch.'
        pairs = history.repeats_within(chapter, before)
        self.assertEqual([(row['first'], row['second'], row['earlier']) for row in pairs], [(1, 5, True)])
        self.assertEqual(history.repeats_within(chapter), [])  # Alone, the chapter repeats nothing.


class Privacy(unittest.TestCase):
    def test_nothing_can_leave_the_machine(self):
        source = (ROOT / 'history.py').read_text(encoding='utf-8')
        for name in ('urllib', 'requests', 'http', 'socket', 'claude_ai', 'anthropic'):
            self.assertNotRegex(source, rf'^\s*(?:import|from)\s+{name}', name)


if __name__ == '__main__':
    unittest.main()
