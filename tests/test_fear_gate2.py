"""Small joins made at the wave-2 integration gate: the studio grade and the Wikipedia title on fear ideas."""
from __future__ import annotations

from contextlib import suppress
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import claude_ai
import longform
import presenter


class Stop(Exception):
    pass


def ffmpeg_command(**options) -> list[str]:
    """The FFmpeg command render_studio would start (nothing is encoded: the fake stops at the first start)."""
    seen = []

    def fake_popen(command, **kwargs):
        seen.append(command)
        raise Stop

    with tempfile.TemporaryDirectory() as folder, patch.object(presenter.subprocess, 'Popen', fake_popen):
        with suppress(Stop):
            presenter.render_studio(shots=[{'start': 0.0, 'end': 1.0, 'kind': 'presenter'}], duration=1.0,
                                    output=Path(folder) / 'out.mp4', encoder='libx264', **options)
    return seen[0]


def video_filter(command: list[str]) -> str | None:
    return command[command.index('-vf') + 1] if '-vf' in command else None


class StudioGradeTests(unittest.TestCase):
    # HD colours (BT.709), said in the picture and written in the file.
    ENDING = ('scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,'
              'setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv')

    def test_without_a_grade_the_filter_is_as_before(self):
        self.assertEqual(video_filter(ffmpeg_command(ass=Path('captions.ass'))), 'ass=captions.ass,' + self.ENDING)
        self.assertEqual(video_filter(ffmpeg_command()), self.ENDING)

    def test_the_grade_goes_before_the_captions(self):
        grade = 'eq=saturation=0.72,vignette=PI/5'
        self.assertEqual(video_filter(ffmpeg_command(ass=Path('captions.ass'), grade=grade)),
                         f'{grade},ass=captions.ass,{self.ENDING}')
        self.assertEqual(video_filter(ffmpeg_command(grade=grade)), f'{grade},{self.ENDING}')


class FearIdeaTests(unittest.TestCase):
    def test_fear_ideas_keep_the_wikipedia_title_for_the_safety_check(self):
        ideas = longform.clean_ideas([{'topic': 'The Dyatlov Pass incident', 'wikipedia': 'Dyatlov Pass incident'},
                                      {'topic': 'A thin legend'}], 'fear')
        self.assertEqual([idea['wikipedia'] for idea in ideas], ['Dyatlov Pass incident', ''])
        self.assertIn('wikipedia', longform.plan_schema('fear')['properties']['more_ideas']['items']['properties'])

    def test_explainer_ideas_are_unchanged(self):
        ideas = longform.clean_ideas([{'topic': 'Why ships float', 'wikipedia': 'Buoyancy'}])
        self.assertNotIn('wikipedia', ideas[0])
        self.assertNotIn('wikipedia', longform.IDEA['properties'])

    def test_fear_settings_can_live_in_env(self):
        self.assertIn('FEAR_HOST_FROM_START', claude_ai.ENV_KEYS)
        self.assertIn('WIKI_CONTACT', claude_ai.ENV_KEYS)


if __name__ == '__main__':
    unittest.main()
