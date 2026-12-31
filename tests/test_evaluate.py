"""Human-rating input, comparison metadata, CSV append, and cancellation."""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import evaluate as evaluation
from highlights import json_bytes


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / 'transcript.json'
        self.ratings = self.root / 'ratings.csv'
        self.path.write_bytes(json_bytes({'segments': [
            {'start': 0, 'end': 40, 'text': 'Why did the alarm fail? The battery was empty.'},
            {'start': 40, 'end': 80, 'text': 'తెలుగు, हिन्दी. This story has its own conclusion.'}]}))
        self.clips = [{'start': start, 'end': start + 40, 'title': 'Story, "test"',
                       'total': 8, 'score': 8, 'scores': {}, 'reason': 'Complete.'} for start in (0, 40)]
        self.settings = {'model': 'test:7b', 'top': 5, 'min_score': 8,
                         'selector_version': 'two-pass-v1', 'window_seconds': 240,
                         'overlap_seconds': 30, 'temperature': .2, 'scoring': {'weights': [1, 2]}}
        self.save_fixture()

    def save_fixture(self):
        raw = json_bytes(self.clips)
        self.path.with_name('clips.json').write_bytes(raw)
        self.path.with_name('candidates.json').write_bytes(json_bytes({
            'settings': self.settings, 'clips_sha256': hashlib.sha256(raw).hexdigest(),
            'transcript_sha256': hashlib.sha256(self.path.read_bytes()).hexdigest()}))

    def rate(self, answers):
        iterator = iter(answers)
        with redirect_stdout(io.StringIO()) as stdout:
            average = evaluation.evaluate(self.path, ratings=self.ratings, input_fn=lambda _: next(iterator))
        return average, stdout.getvalue()

    def rows(self):
        with self.ratings.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def test_lists_text_and_records_average_settings_and_each_rating(self):
        average, text = self.rate(['5', '1'])
        self.assertEqual(average, 3)
        self.assertIn('Why did the alarm fail?', text)
        self.assertIn('తెలుగు, हिन्दी.', text)
        self.assertIn('Average: 3.00/5', text)
        row = self.rows()[0]
        self.assertEqual(row['model'], 'test:7b')
        self.assertEqual(float(row['average_rating']), 3)
        self.assertEqual(json.loads(row['settings_json']), self.settings)
        self.assertEqual([m['rating'] for m in json.loads(row['ratings_json'])], [5, 1])

    def test_bad_ratings_are_reprompted(self):
        average, text = self.rate(['0', '6', '3.5', 'bad', ' 4 ', '2'])
        self.assertEqual(average, 3)
        self.assertEqual(text.count('Please enter'), 4)

    def test_appends_runs_from_different_models(self):
        self.rate(['3', '3'])
        self.settings['model'] = 'comparison:7b'
        self.save_fixture()
        self.rate(['5', '5'])
        self.assertEqual([r['model'] for r in self.rows()], ['test:7b', 'comparison:7b'])
        self.assertEqual([float(r['average_rating']) for r in self.rows()], [3, 5])

    def test_cancel_midway_keeps_previous_csv_unchanged(self):
        self.rate(['3', '3'])
        before = self.ratings.read_bytes()
        with self.assertRaises(KeyboardInterrupt):
            self.rate(['5', 'q'])
        self.assertEqual(self.ratings.read_bytes(), before)

    def test_eof_cancels_without_saving(self):
        def eof(_):
            raise EOFError()
        with redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            evaluation.evaluate(self.path, ratings=self.ratings, input_fn=eof)
        self.assertFalse(self.ratings.exists())

    def test_stale_clips_or_transcript_are_not_mislabeled_as_current_model(self):
        for path in (self.path, self.path.with_name('clips.json')):
            original = path.read_bytes()
            path.write_bytes(original + b'\n')
            with self.assertRaisesRegex(ValueError, 'do not match'):
                self.rate([])
            path.write_bytes(original)
        self.assertFalse(self.ratings.exists())

    def test_empty_selection_has_no_average_or_csv(self):
        self.clips = []
        self.save_fixture()
        average, text = self.rate([])
        self.assertIsNone(average)
        self.assertIn('No clips to rate', text)
        self.assertFalse(self.ratings.exists())

    def test_existing_incompatible_csv_is_preserved(self):
        self.ratings.write_text('different,columns\n1,2\n')
        with self.assertRaisesRegex(ValueError, 'different columns'):
            self.rate(['3', '3'])
        self.assertEqual(self.ratings.read_text(), 'different,columns\n1,2\n')


if __name__ == '__main__':
    unittest.main()
