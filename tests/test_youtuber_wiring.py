"""The playbook wired into the writer prompts (youtuber/INTEGRATION.md). Offline: no Claude call is made."""
from types import SimpleNamespace
import unittest

import autopilot
import claude_ai
import judge
import longform
import scriptwriter
from youtuber import gate, writer


def plan(genre='fear', count=7):
    return {'genre': genre, 'title': 'The light on Gallow Ness', 'keyword': 'Gallow Ness light', 'promise': 'What the log shows',
            'topic': 'an island keeper', 'resolution': 'unsolved', 'pinned_comment': 'What do you make of the log?',
            'opening': {'hook_type': 'anomaly', 'hook_line': 'The lamp was burning, and nobody was there.'},
            'chapters': [{'title': f'Part {n}', 'summary': 's', 'beats': ['b']} for n in range(1, count + 1)],
            'open_loops': [{'question': 'Who lit the lamp?', 'opened_in': 1, 'paid_in': 5}]}


def with_kit(genre='fear'):
    out = plan(genre)
    kit = writer.start(genre, 'unsolved mysteries' if genre == 'fear' else 'science facts', seed='run1')
    return {**out, 'youtuber': writer.settle(kit, out, None)}


REPORT = ['The inquest file and the accounts of the searchers record what was found inside the hut on that slope.'] * 6


class WiringTests(unittest.TestCase):
    def test_with_the_kit_no_stock_link_is_handed_out(self):
        for genre in ('fear', 'explainer'):
            made = with_kit(genre)
            for index in range(7):
                prompt = longform.chapter_prompt(made, index, 200)
                self.assertNotIn('Stock link', prompt)
                self.assertFalse([link for link in longform.STOCK_LINKS if link in prompt])
            self.assertIn('Stock link', longform.chapter_prompt(plan(genre), 2, 200))

    def test_only_one_of_the_two_voice_checks_can_buy_a_rewrite(self):
        """With the kit the gate's small voice_fix is the paid one; without it, the chapter's one retry."""
        class Engine:
            def __init__(self):
                self.asked = []

            def ask_json(self, system, prompt, schema, **options):
                self.asked.append(prompt)
                return {'segments': [{'say': ' '.join(REPORT[:3]), 'visual': 'snow hut', 'shots': [], 'visual_alt': 'snow',
                                      'beat': 'calm', 'caption': '', 'headline': '', 'chill': 0}] * 2, 'check_facts': []}

        for made, requests in ((with_kit(), 1), (plan(), 2)):
            engine = Engine()
            chapter = longform.write_chapter(engine, made, 2, 108, 'unsolved mysteries')
            self.assertGreaterEqual(len(longform.stiff_problems(chapter)), longform.STIFF_RETRY)
            self.assertEqual(len(engine.asked), requests)

    def test_the_plan_request_carries_the_playbook_and_keeps_the_market_brief(self):
        asked = []

        class Engine:
            def ask_json(self, system, prompt, schema, **options):
                asked.append((system, prompt, schema))
                raise longform.AIError('stop')

        for minutes, full in ((10, True), (20, False)):
            kit = writer.start('fear', 'unsolved mysteries', seed='run1', minutes=minutes)
            with self.assertRaises(longform.AIError):
                longform.write_plan(Engine(), 'unsolved mysteries', minutes, [], genre='fear', brief='<market_brief/>', youtuber=kit)
            system, prompt, schema = asked[-1]
            self.assertIn('<market_brief/>', prompt)
            self.assertEqual(('<youtuber>' in system, 'retention_map' in schema['properties'], 'hook_exit = ' in prompt),
                             (full, full, full))
        self.assertNotIn('retention_map', longform.plan_schema('fear')['properties'])

    def test_every_override_still_finds_its_sentence(self):
        """A prompt edited since: update the pair in youtuber/writer.py OVERRIDES, or drop it."""
        texts = '\n'.join((longform.FEAR_CHAPTER_SYSTEM, longform.CHAPTER_SYSTEM, longform.FEAR_PLAN_SYSTEM,
                           scriptwriter.SYSTEM_FEAR, scriptwriter.SYSTEM))
        for old, _ in writer.OVERRIDES:
            self.assertIn(old, texts)

    def test_without_the_kit_nothing_changes(self):
        for genre in ('fear', 'explainer'):
            self.assertEqual(longform.chapter_system(genre), longform.chapter_system(genre, plan(genre)))
            self.assertNotIn('<youtuber>', longform.chapter_system(genre))

    def test_every_chapter_shares_one_cached_prefix(self):
        for genre in ('fear', 'explainer'):
            made = with_kit(genre)
            system = longform.chapter_system(genre, made)
            self.assertEqual(system.count('</youtuber>'), 1)
            self.assertNotIn(longform.SPOKEN_STYLE, system)
            prompts = [longform.chapter_prompt(made, index, 200) for index in range(7)]
            self.assertEqual(len({p.split(claude_ai.CACHE_PREFIX_END)[0] for p in prompts}), 1)
            self.assertIn('Leave the hook by hook_exit', prompts[0].split(claude_ai.CACHE_PREFIX_END)[1])
            self.assertIn('ending_shape', prompts[-1].split(claude_ai.CACHE_PREFIX_END)[1])
            self.assertNotIn('inviting a subscribe', prompts[-1])

    def test_the_fear_opening_drops_the_old_examples(self):
        self.assertIn('never reuse them', longform.chapter_prompt(plan(), 0, 260))
        self.assertNotIn('never reuse them', longform.chapter_prompt(with_kit(), 0, 260))

    def test_the_voice_fix_never_takes_the_review_or_a_judge_gate(self):
        order = judge.CUT_ORDER
        self.assertLess(order.index('voice_fix'), order.index('review'))
        self.assertGreater(order.index('voice_fix'), order.index('rewrite'))
        self.assertLess(claude_ai.projected_cost('voice_fix', claude_ai.MODEL, 'low'), 0.04)
        self.assertLess(gate.EST_USD, 0.04)

    def test_the_voice_gate_asks_once_and_keeps_the_better_lines(self):
        made = with_kit()
        stiff = ['It was reported that the lamp was not extinguished.', 'The door was found to be secured from within.',
                 'The record shows that the vessel was subsequently located.', 'An inquiry was conducted by the board.',
                 'It should be noted that the log was found to be complete.', 'The keeper was not located by the searchers.',
                 'The island was searched by the relief crew.', 'No explanation was provided by the authorities.'] * 2
        chapters = [{'title': f'Part {n}', 'segments': [{'lines': list(stiff)}]} for n in range(1, 8)]
        asked = []

        class Engine:
            def ask_json(self, system, prompt, schema, **options):
                asked.append(options['step'])
                return {'lines': []}

        class Judge:
            def __init__(self, room):
                self.room = room

            def allow(self, item):
                return self.room

        service = SimpleNamespace(_update=lambda run, **more: None)
        for room, calls in ((False, 0), (True, 1)):
            asked.clear()
            out = autopilot.AutopilotService._voice_gate(service, {}, Engine(), Judge(room), made, chapters, '')
            self.assertEqual((len(asked), len(out)), (calls, 7))


if __name__ == '__main__':
    unittest.main()
