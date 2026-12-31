"""Integration gate after wave 3: the planned opening's host shots and sound accents find a fear turn."""
import unittest

import autopilot
from autopilot import AutopilotService

# Segment 2 starts with a fear turn word ("Nobody"); none starts with an explainer one, so an explainer falls
# back to the usual place, the fourth segment.
LINES = ['On 3 March 1962 Mary Ellis locked her front door.', 'Her sister came by at noon.',
         'Nobody had seen her leave.', 'The kettle was still warm.', 'The police came at dusk.', 'She was never found.']
CHAPTER = {'segments': [{'lines': [line]} for line in LINES]}
OWNERS = list(range(len(LINES)))
TIMES = [{'index': n, 'start': n * 5.0, 'end': n * 5.0 + 4.5} for n in OWNERS]
OVERLAY = [{'index': n, 'start': n * 5.0 + 0.1} for n in OWNERS]


class OpeningTurnGenreTests(unittest.TestCase):
    def test_a_fear_opening_uses_the_fear_turn_words(self):
        self.assertEqual(AutopilotService._opening_hosts(CHAPTER, TIMES, OWNERS, 'fear'), {0, 2})
        self.assertEqual(AutopilotService._opening_accents(CHAPTER, OVERLAY, TIMES, OWNERS, genre='fear'),
                         [(0.0, autopilot.OPENING_HIT), (10.1, autopilot.TURN_HIT)])

    def test_an_explainer_opening_is_unchanged(self):
        self.assertEqual(AutopilotService._opening_hosts(CHAPTER, TIMES, OWNERS), {0, 3})
        self.assertEqual(AutopilotService._opening_accents(CHAPTER, OVERLAY, TIMES, OWNERS),
                         [(0.0, autopilot.OPENING_HIT), (15.1, autopilot.TURN_HIT)])


if __name__ == '__main__':
    unittest.main()
