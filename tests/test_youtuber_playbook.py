"""The YouTuber playbook files: the cached prompt core stays small, the genre switch is complete and plugs into the
app's own hook enums, and the design documents and the Dyatlov before/after fixture are present and sane."""
import json
from pathlib import Path
import re
import unittest

PACKAGE = Path(__file__).resolve().parents[1] / 'youtuber'
CORE = PACKAGE / 'prompt_core.md'
GENRES = PACKAGE / 'genres.json'
CHARS_PER_TOKEN = 3.6  # closer to real Claude tokens than words x 1.35, which read 10-15% low on this text
CORE_TOKEN_CAP = 2500
CARD_TOKEN_CAP = 105
TAGS = {'all', 'long', 'short', 'plan', 'fear'}
# Copied from longform.FEAR_HOOK_TYPES / HOOK_TYPES (not imported: longform is being edited by another job and pulls
# heavy modules). If longform's enums change, update both places.
FEAR_HOOK_TYPES = {'cold_moment', 'anomaly', 'last_trace', 'artifact', 'ironic_reveal', 'open_question'}
EXPLAINER_HOOK_TYPES = {'misconception', 'result_first', 'story_moment', 'hidden_cost', 'contrast',
                        'specific_question'}
# Which tagged sections each writer step reads (ARCHITECTURE.md section 6).
STEP_SECTIONS = {
    'pitch': lambda title, tag: title.startswith(('FACTS', 'HOOK', 'GENRE SWITCH')),
    'plan': lambda title, tag: tag != 'short',
    'chapter': lambda title, tag: tag not in ('short', 'plan'),
    'short': lambda title, tag: tag in ('all', 'short', 'fear'),
}
STEP_TOKEN_CAPS = {'pitch': 550, 'plan': 2300, 'chapter': 2100, 'short': 1700}


def tokens(text: str) -> int:
    return round(len(text) / CHARS_PER_TOKEN)


def core_sections() -> list[tuple[str, str, str]]:
    """(title, tag, body) for every '## ' section of prompt_core.md, its loader comment removed."""
    text = re.sub(r'<!--.*?-->', '', CORE.read_text(encoding='utf-8'), flags=re.S)
    out = []
    for chunk in re.split(r'\n(?=## )', text):
        head = chunk.splitlines()[0]
        if not head.startswith('## '):
            continue
        found = re.search(r'\[(\w+)\]\s*$', head)
        out.append((head[3:].strip(), found.group(1) if found else '', chunk))
    return out


class PromptCoreTest(unittest.TestCase):
    def test_core_fits_the_cached_budget(self):
        text = re.sub(r'<!--.*?-->', '', CORE.read_text(encoding='utf-8'), flags=re.S)
        self.assertLessEqual(tokens(text), CORE_TOKEN_CAP)

    def test_every_section_is_tagged(self):
        sections = core_sections()
        self.assertGreaterEqual(len(sections), 10)
        for title, tag, _ in sections:
            self.assertIn(tag, TAGS, title)

    def test_step_slices_fit(self):
        sections = core_sections()
        for step, wanted in STEP_SECTIONS.items():
            body = ' '.join(chunk for title, tag, chunk in sections if wanted(title, tag))
            self.assertLessEqual(tokens(body), STEP_TOKEN_CAPS[step], step)
            self.assertIn('GENRE SWITCH', body, step)

    def test_core_teaches_the_youtuber_voice(self):
        text = CORE.read_text(encoding='utf-8')
        for needed in ('"you"', 'Contractions', '"..."', 'LOOP LEDGER', 'retention_map', 'hook_type',
                       'Never invent a quote', 'Call back', 'never as the victim'):
            self.assertIn(needed, text)

    def test_core_never_asks_for_the_documentary_register(self):
        lowered = CORE.read_text(encoding='utf-8').lower()
        for wrong in ('let\'s go back', 'from the inside', 'kettle', 'coat on', 'here\'s the part', 'where it gets strange',
                      'a little amused'):  # sayable lines get echoed in every video
            self.assertNotIn(wrong, lowered)
        for wrong in ('third person', 'past tense', 'documentary-style', 'grave narrator', 'outside narrator'):
            self.assertNotIn(wrong, lowered)


    def test_core_bans_what_the_first_library_got_wrong(self):
        text = CORE.read_text(encoding='utf-8')
        for needed in ('Never claim you did something', 'Never amused', 'hook_exit', 'short_shape', 'ending_shape',
                       'at most one sentence in six', 'last words of its line', 'only when the sources state it'):
            self.assertIn(needed, text)


class GenresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(GENRES.read_text(encoding='utf-8'))

    def test_defaults_point_at_genres(self):
        for parent, key in self.data['defaults'].items():
            self.assertIn(key, self.data['genres'])
            self.assertEqual(self.data['genres'][key]['parent'], parent)

    def test_every_genre_is_complete(self):
        required = {'parent', 'label', 'match', 'persona', 'hook', 'structure', 'pacing_wpm', 'long_minutes',
                    'chapter_seconds', 'ending', 'banned', 'cta', 'card', 'checker'}
        fear = [key for key, g in self.data['genres'].items() if g['parent'] == 'fear']
        self.assertGreaterEqual(len(fear), 3)
        for key, genre in self.data['genres'].items():
            self.assertTrue(required <= set(genre), key)
            self.assertIn(genre['parent'], ('fear', 'explainer'), key)
            allowed = FEAR_HOOK_TYPES if genre['parent'] == 'fear' else EXPLAINER_HOOK_TYPES
            self.assertTrue(genre['hook']['types'] and set(genre['hook']['types']) <= allowed, key)
            self.assertTrue(135 <= genre['pacing_wpm']['long'] <= 170, key)
            self.assertTrue(set(genre['long_minutes']['allowed']) <= {10, 15, 20}, key)
            self.assertIn(genre['long_minutes']['preferred'], genre['long_minutes']['allowed'], key)
            self.assertLessEqual(tokens(genre['card']), CARD_TOKEN_CAP, key)
            self.assertTrue(genre['card'].startswith('GENRE CARD:'), key)
            self.assertIsInstance(genre['banned'], list)

    def test_rotation_shapes_are_explained_in_the_core(self):
        core = CORE.read_text(encoding='utf-8')
        for kind in ('hook_exit', 'ending_shape', 'short_shape', 'rehook'):
            for shape in self.data['rotation'][kind]:
                self.assertRegex(core, r'\b' + shape + r's?\b', (kind, shape))

    def test_no_subscribe_ask_in_true_crime(self):
        self.assertFalse(self.data['genres']['true_crime']['cta']['mid_ask'])

    def test_fear_resolutions_are_covered(self):
        covered = {value for g in self.data['genres'].values() if g['parent'] == 'fear'
                   for value in g['match']['resolution']}
        self.assertEqual(covered, {'solved', 'unsolved', 'legend'})


class DesignDocsTest(unittest.TestCase):
    def test_bible_and_architecture_exist_with_their_parts(self):
        bible = (PACKAGE / 'BIBLE.md').read_text(encoding='utf-8')
        for part in ('Persona', 'hook', 'Open loops', 'Pauses and reveals', 'Endings', 'Per-genre playbooks',
                     'Banned AI', 'Ethics', 'Sources'):
            self.assertIn(part, bible)
        arch = (PACKAGE / 'ARCHITECTURE.md').read_text(encoding='utf-8')
        for part in ('Retention map', 'open-loop ledger', 'naturalness gate', 'voice_fix', 'Token and dollar impact',
                     '### longform.py', '### scriptwriter.py', '### judge.py', '### claude_ai.py'):
            self.assertIn(part, arch)

    def test_no_secrets_in_the_package_text(self):
        for path in PACKAGE.rglob('*'):
            if path.is_file() and path.suffix in ('.md', '.json', '.py'):
                text = path.read_text(encoding='utf-8', errors='ignore')
                self.assertNotRegex(text, r'AIza[0-9A-Za-z_\-]{20,}', path.name)
                self.assertNotRegex(text, r'sk-ant-[0-9A-Za-z_\-]{10,}', path.name)


class DyatlovFixtureTest(unittest.TestCase):
    """The gap audit's 25 own-channel lines: the 'after' side must be more spoken than the 'before' side."""
    SPOKEN = re.compile(r"\b(?:you|your|we|let['’]s)\b|\b\w+(?:n['’]t|['’](?:re|ve|ll|d|m))\b|\b(?:it|that|here|there|"
                        r"what|nobody)['’]s\b", re.I)

    def test_after_is_more_spoken(self):
        rows = json.loads((PACKAGE / 'data' / 'dyatlov_before_after.json').read_text(encoding='utf-8'))
        self.assertEqual(len(rows), 25)
        before = ' '.join(row['before'] for row in rows)
        after = ' '.join(row['after'] for row in rows)
        self.assertGreater(len(self.SPOKEN.findall(after)), 3 * max(1, len(self.SPOKEN.findall(before))))
        self.assertTrue(before.startswith('On 26 February 1959'))


if __name__ == '__main__':
    unittest.main()
