"""Real render test: nonzero seek, pause cuts, frame-level first/middle/last cues."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image
from local_runtime import executable
from render import render_clips


class CaptionRenderTests(unittest.TestCase):
    def test_first_middle_last_frames_and_word_times_after_jump_cuts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source.mp4'
            ffmpeg = executable('ffmpeg')
            subprocess.run([ffmpeg, '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            'color=c=black:s=360x640:r=30:d=10', '-f', 'lavfi', '-i',
                            'anullsrc=r=48000:cl=stereo', '-t', '10', '-c:v', 'libx264',
                            '-preset', 'ultrafast', '-c:a', 'aac', str(source)], check=True)
            words = [{'word': name, 'start': a, 'end': b} for name, a, b in [
                ('First', 2.4, 2.7), ('pair', 2.8, 3.1),
                ('Middle', 5.0, 5.3), ('pair', 5.4, 5.7),
                ('Last', 8.0, 8.3), ('pair', 8.4, 8.7)]]
            (root / 'transcript.json').write_text(json.dumps({'words': words}))
            (root / 'clips.json').write_text('[{"start":2.137,"end":9,"title":"Sync test ⚡"}]', encoding='utf-8')
            paths = render_clips(source, clips_path=root / 'clips.json', music='off', sfx='off',
                                 effects='on', caption_style='classic', title_overlay=True)
            report = json.loads((root / 'render_report.json').read_text(encoding='utf-8'))['clips'][0]
            self.assertEqual(report['caption_sync']['status'], 'passed')
            self.assertEqual(report['caption_sync']['checked_groups'], 3)
            cuts = report['timeline']['removed']
            clip_start = 2.137
            for group_index, word_index in enumerate((0, 2, 4)):
                cue = report['caption_cues'][group_index]
                for boundary, expected in [('start', words[word_index]['start']), ('end', words[word_index + 1]['end'])]:
                    relative = expected - clip_start
                    shifted = relative - sum(c['end'] - c['start'] for c in cuts if c['end'] <= relative)
                    self.assertAlmostEqual(cue[boundary], shifted, places=6)
                for moment, visible in [(cue['start'] - .08, False), (cue['start'] + .08, True),
                                        (cue['end'] - .08, True), (cue['end'] + .08, False)]:
                    frame = root / 'frame.png'
                    subprocess.run([ffmpeg, '-v', 'error', '-y', '-ss', str(max(0, moment)),
                                    '-i', str(paths[0]), '-frames:v', '1', str(frame)], check=True)
                    pixels = np.asarray(Image.open(frame).convert('RGB'))[1280:1536]
                    count = int(np.count_nonzero(np.max(pixels, axis=2) > 180))
                    self.assertEqual(count > 100, visible, f'group {group_index + 1}, t={moment}, white pixels={count}')
            self.assertGreater(report['timeline']['removed_seconds'], 3)
            self.assertLessEqual(len(report['zooms']), 4)


if __name__ == '__main__':
    unittest.main()
