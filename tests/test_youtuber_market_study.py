"""The market study data file the youtuber playbook reads: present, well formed, and free of bulk text or secrets."""
import json
from pathlib import Path
import re
import unittest

STUDY = Path(__file__).resolve().parents[1] / 'youtuber' / 'data' / 'market_study.json'


class MarketStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = STUDY.read_text(encoding='utf-8')
        cls.data = json.loads(cls.text)

    def test_buckets_have_core_numbers(self):
        for bucket in ('fear_long', 'fear_short', 'other_long', 'other_short'):
            core = self.data['buckets'][bucket]['core']
            self.assertGreater(core['views_per_day']['n'], 10, bucket)
            self.assertIsNotNone(core['duration_minutes']['median'], bucket)
            self.assertIn('feature_share', self.data['buckets'][bucket]['titles'])

    def test_long_form_chapter_numbers(self):
        for bucket in ('fear_long', 'other_long'):
            chapters = self.data['buckets'][bucket]['chapters']
            self.assertGreater(chapters['n_with'], 5)
            self.assertGreater(chapters['mean_spacing_seconds']['median'], 30)

    def test_quota_within_research_cap(self):
        self.assertLessEqual(self.data['quota']['units_spent'], 1500)

    def test_comment_paraphrases_are_short_and_few(self):
        para = self.data['comments']['paraphrases']
        for item in para['complaints'] + para['praise']:
            self.assertLess(len(item), 220)
        self.assertLessEqual(len(para['complaints']) + len(para['praise']), 25)

    def test_no_keys_or_raw_comment_dumps(self):
        self.assertNotRegex(self.text, r'AIza[0-9A-Za-z_\-]{20,}')
        self.assertNotRegex(self.text, r'sk-ant-[0-9A-Za-z_\-]{10,}')
        self.assertNotIn('textDisplay', self.text)
        self.assertLess(len(self.text), 200_000)


if __name__ == '__main__':
    unittest.main()
