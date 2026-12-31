"""youtuber.writer, ledger and gate: the cached block, the rotation, the per-chapter tail, the loop ledger and the fact
lock on rewritten lines. Free and offline; usage files go to a temporary folder."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from youtuber import gate, ledger, writer  # noqa: E402

PLAN = {'title': 'The empty ferry', 'topic': 'A ferry found drifting', 'resolution': 'unsolved', 'genre': 'fear',
        'opening': {'hook_type': 'anomaly'}, 'chapters': [{'title': str(n)} for n in range(7)],
        'open_loops': [{'question': 'Why was the ferry engine still running?', 'opened_in': 1, 'paid_in': 3},
                       {'question': 'Who signed the passenger list twice?', 'opened_in': 2, 'paid_in': 7}]}
STIFF = ('The vessel was discovered by the harbor authorities on the morning of 4 March. The engine was found to be '
         'running. The record shows that the passenger list was signed twice. It is not known who signed it. The '
         'captain was not located. An inquiry was conducted by the port. The inquiry was concluded in the month of June.')


def chapter(text):
    lines = [s.strip() + '.' for s in text.split('.') if s.strip()]
    return {'title': 'x', 'segments': [{'lines': lines}]}


class Block(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'usage.json'

    def settle(self, seed, plan=PLAN, parent='fear', niche='unsolved mysteries'):
        return writer.settle(writer.start(parent, niche, seed=seed, path=self.path), plan, None, path=self.path)

    def test_budget_and_stability(self):
        for parent, niche in (('fear', 'unsolved mysteries'), ('fear', 'true crime'), ('explainer', 'space')):
            kit = self.settle('a', dict(PLAN, resolution=''), parent, niche)
            self.assertLessEqual(writer.tokens(kit['block']), 2700)
            self.assertEqual(kit['block'], self.settle('a', dict(PLAN, resolution=''), parent, niche)['block'])
            self.assertTrue(2 <= len(kit['examples']) <= 4)
            self.assertIn('GENRE CARD', kit['block'])
        self.assertLessEqual(writer.tokens(writer.shorts('fear', 'ghost stories', 2, seed='a', path=self.path)['block']), 2100)

    def test_fear_rules_only_in_fear(self):
        self.assertIn('FEAR RULES', self.settle('a')['block'])
        self.assertNotIn('FEAR RULES', self.settle('a', dict(PLAN, resolution=''), 'explainer', 'space')['block'])

    def test_rotation_never_repeats_until_it_must(self):
        exits, ends, shown = [], [], []
        for n in range(5):
            kit = self.settle(f'run{n}')
            writer.record(f'run{n}', kit, self.path)
            exits.append(kit['hook_exit'])
            ends.append(kit['ending_shape'])
            shown += kit['examples']
        self.assertEqual(len(set(exits)), 5)
        self.assertEqual(len(set(ends[:4])), 4)
        self.assertGreaterEqual(len(set(shown)), 12)  # three passages exist, so the fourth video reuses one

    def test_two_shorts_get_two_shapes(self):
        kit = writer.shorts('fear', 'true crime', 3, seed='a', path=self.path)
        self.assertEqual(len(set(kit['short_shapes'])), 3)

    def test_close_to_a_real_event_is_never_shown(self):
        for n in range(30):
            for item in writer.pick_examples('creepy_history', 'long', f's{n}', [], topic='The Brooklyn Bridge caisson disease'):
                self.assertNotIn('caisson', item.get('skip_topics'))

    def test_genres(self):
        self.assertEqual(writer.resolve_genre('fear', resolution='solved', text='the murder of a baker'), 'true_crime')
        self.assertEqual(writer.resolve_genre('fear', resolution='legend'), 'ghost_legend')
        self.assertEqual(writer.resolve_genre('fear', resolution='solved', text='the asylum fire disaster'), 'creepy_history')
        self.assertEqual(writer.resolve_genre('explainer', text='how a black hole forms in space'), 'space')
        self.assertEqual(writer.resolve_genre('explainer'), 'explainer')

    def test_retention_gaps_are_filled(self):
        kit = writer.settle(writer.start('fear', '', seed='a', path=self.path), PLAN,
                            {'plants': [{'detail': 'the wet rope', 'planted_in': 2, 'paid_in': 5}, {'detail': 'bad', 'planted_in': 9, 'paid_in': 1}],
                             'rehooks': [{'chapter': 3, 'device': 'callback', 'hint': 'the rope'}], 'last_image': 4}, path=self.path)
        keep = kit['retention']
        self.assertEqual(len(keep['plants']), 1)
        self.assertEqual([r['chapter'] for r in keep['rehooks']], [2, 3, 4, 5, 6])
        self.assertTrue(all(a['device'] != b['device'] for a, b in zip(keep['rehooks'], keep['rehooks'][1:])))
        self.assertEqual(keep['cta_after'], 3)

    def test_tail(self):
        plan = dict(PLAN, youtuber=self.settle('a'))
        self.assertIn('hook_exit = ', writer.tail(plan, 0))
        self.assertIn('close: Why was the ferry engine still running', writer.tail(plan, 2))
        self.assertIn('One subscribe line', writer.tail(plan, 2))
        self.assertIn('never ask again: Why was the ferry', writer.tail(plan, 5))
        self.assertIn('ending_shape = ', writer.tail(plan, 6))
        self.assertEqual(writer.tail(PLAN, 0), '')
        pairs = [tuple(p) for p in plan['youtuber']['signposts'].values()]
        self.assertEqual(len({x for p in pairs for x in p}), sum(map(len, pairs)))

    def test_wire(self):
        self.assertEqual(writer.wire('A OLD B', '', 'OLD'), 'A OLD B')
        wired = writer.wire('A OLD B', '<youtuber>x</youtuber>', 'OLD')
        self.assertNotIn('OLD', wired)
        self.assertTrue(wired.endswith('</youtuber>'))


class Light(unittest.TestCase):
    def test_a_20_minute_video_gets_the_short_block(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'usage.json'
            kit = writer.start('fear', 'unsolved mysteries', seed='a', minutes=20, path=path)
            self.assertEqual((kit['plan_block'], writer.plan_tail(kit)), ('', ''))
            made = writer.settle(kit, PLAN, None)
            self.assertLessEqual(writer.tokens(made['block']), 1600)
            self.assertEqual(made['examples'], [])
            self.assertEqual(len(made['retention']['rehooks']), 5)  # code fills the map
            writer.record('v1', made)
            self.assertEqual(writer.usage(path)[0]['id'], 'v1')  # the kit remembers the app's own store

    def test_run_json_gets_labels_only(self):
        made = writer.saved(writer.settle(writer.start('fear', '', seed='a', path=Path('missing.json')), PLAN, None), {'mean': 81.0})
        self.assertEqual((made['genre_key'], made['score']), ('unsolved_mystery', 81.0))
        self.assertNotIn('block', made)


class Ledger(unittest.TestCase):
    def test_unpaid_and_reasked(self):
        texts = ['Why was the ferry engine still running?', 'A list turns up.', 'The weather was calm that night.',
                 'So why was the ferry engine still running?', 'x', 'y', 'Two people signed the passenger list. One signed twice.']
        found = {(i['chapter'], i['code']) for i in ledger.verify(texts, PLAN)}
        self.assertIn((2, 'LOOP_UNPAID'), found)
        self.assertIn((3, 'LOOP_REASKED'), found)
        self.assertNotIn((6, 'LOOP_UNPAID'), found)

    def test_no_loops(self):
        self.assertEqual(ledger.verify(['a', 'b'], {}), [])


class Gate(unittest.TestCase):
    def test_fact_lock(self):
        old = "The harbor log says two men, not three, left Corran Quay in 1952."
        self.assertEqual(gate.fact_lock(old, "Two men left Corran Quay in 1952. Not three. That's what the harbor log says."), '')
        self.assertIn('negation', gate.fact_lock("He wasn't aboard that night.", "He was aboard that night."))
        for new, why in (("The harbor log says three men, not two or three, left Corran Quay in 1952.", 'numbers'),
                         ("Captain Reed's log says two men, not three, left Corran Quay in 1952.", 'name'),
                         ("Two men, not three, left Corran Quay in 1952.", 'hedge')):
            self.assertIn(why, gate.fact_lock(old, new), new)

    def test_stiff_chapters_ask_for_one_small_fix(self):
        result = gate.run([chapter(STIFF)] * 3, PLAN)
        self.assertEqual(result['action'], 'voice_fix')
        self.assertLessEqual(len(result['targets']), gate.MAX_LINES)
        system, prompt, schema = gate.voice_fix_request(result)
        self.assertLess(writer.tokens(system + prompt), 3500)
        answer = {'lines': [{'id': n, 'text': t['text'].replace('.', ' in 1999.')} for n, t in enumerate(result['targets'])]}
        refused = gate.apply_voice_fix(result, PLAN, answer)
        self.assertEqual(refused['applied'], 0)
        self.assertEqual(refused['chapters'], result['chapters'])
        self.assertEqual(gate.apply_voice_fix(result, PLAN, None)['applied'], 0)

    def test_a_safe_better_line_is_used(self):
        result = gate.run([chapter('Filler here.'), chapter(STIFF), chapter('End.')], PLAN)
        better = {'It is not known who signed it.': "Nobody knows who signed it, and you'd want to.",
                  'The engine was found to be running.': "The engine's still running.",
                  'The record shows that the passenger list was signed twice.': "Somebody's signed the passenger list twice."}
        rows = [{'id': n, 'text': next(v for k, v in better.items() if t['text'] == k)} for n, t in enumerate(result['targets'])
                if t['text'] in better]
        self.assertTrue(rows)
        done = gate.apply_voice_fix(result, PLAN, {'lines': rows})
        self.assertGreater(done['applied'], 0)
        self.assertGreater(done['scores'][1], result['scores'][1])

    def test_planned_lines_are_never_changed(self):
        plan = dict(PLAN, opening={'hook_line': 'It was not their boat.'}, chill_beats=[{'payoff_line': 'It is still running.'}])
        out = gate.run([chapter('It was not their boat. It is still running. It is not known who signed it.')], plan)
        lines = out['chapters'][0]['segments'][0]['lines']
        self.assertEqual(lines[:2], ['It was not their boat.', 'It is still running.'])
        self.assertFalse({t['text'] for t in out['targets']} & set(lines[:2]))

    def test_a_broken_chapter_never_stops_the_video(self):
        self.assertEqual(gate.run([None], PLAN)['action'], 'pass')


if __name__ == '__main__':
    unittest.main()
