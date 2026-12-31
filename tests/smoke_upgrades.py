"""Real FFmpeg smoke test using generated tones; no downloads or models needed."""
import json
from pathlib import Path
import subprocess
import sys
import wave
import numpy as np
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_runtime import ROOT, executable
from render import render_clips
from audio_mix import audio_mix


def ffmpeg(*args):
    subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-y', *args], check=True)


def check_ducking(root, assets):
    rate = 48000
    time = np.arange(6 * rate) / rate
    samples = .2 * np.sin(2 * np.pi * 1000 * time) * ((time < 2) | (time >= 4))
    voice = root / 'ducking-voice.wav'
    with wave.open(str(voice), 'wb') as stream:
        stream.setparams((2, 2, rate, 0, 'NONE', 'not compressed'))
        stream.writeframes((np.column_stack([samples, samples]) * 32767).astype('<i2').tobytes())
    extra, options = audio_mix({'music_file': str(assets / 'music' / 'test.wav'), 'events': []}, 6, 'anull', 'low')
    mixed = root / 'ducking-mix.wav'
    ffmpeg('-i', str(voice), *extra, *options, '-ar', str(rate), '-ac', '1', '-c:a', 'pcm_s16le', str(mixed))
    with wave.open(str(mixed), 'rb') as stream:
        output = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2') / 32768

    def amplitude(start, frequency):
        part = output[int(start * rate):int((start + .5) * rate)]
        t = np.arange(len(part)) / rate
        return float(abs(2 * np.mean(part * np.exp(-2j * np.pi * frequency * t))))

    under_speech, in_gap = amplitude(1, 220), amplitude(3, 220)
    speech = amplitude(1, 1000)
    assert under_speech < in_gap * .6, (under_speech, in_gap)
    assert abs(speech - .2) < .015, speech
    assert abs(len(output) / rate - 6) < .02
    (root / 'ducking_check.json').write_text(json.dumps({
        'music_under_speech': under_speech, 'music_in_gap': in_gap,
        'speech_amplitude_expected': .2, 'speech_amplitude_actual': speech}, indent=2))
    print(f'PASS: music amplitude ducks from {in_gap:.5f} to {under_speech:.5f}; speech stays {speech:.5f}.')


def main():
    root = ROOT / 'outputs' / 'upgrade-smoke'
    root.mkdir(parents=True, exist_ok=True)
    assets = root / 'assets'
    for folder in ('music', 'sfx'):
        (assets / folder).mkdir(parents=True, exist_ok=True)
    ffmpeg('-f', 'lavfi', '-i', 'color=c=0x182331:s=640x360:r=30', '-f', 'lavfi', '-i',
           'sine=frequency=440:duration=7', '-t', '7', '-c:v', 'libx264', '-preset', 'ultrafast',
           '-c:a', 'aac', str(root / 'source.mp4'))
    for index, name in enumerate(('whoosh_1', 'pop_1', 'ding_1', 'impact_1', 'meme_laugh_1')):
        ffmpeg('-f', 'lavfi', '-i', f'sine=frequency={700 + index * 100}:duration=0.3',
               str(assets / 'sfx' / f'{name}.wav'))
    ffmpeg('-f', 'lavfi', '-i', 'sine=frequency=220:duration=1', str(assets / 'music' / 'test.wav'))
    check_ducking(root, assets)
    words = [{'word': text, 'start': i * .5, 'end': i * .5 + .4}
             for i, text in enumerate(['Hello', 'తెలుగు', 'నమస్తే', '50', 'लाख', 'अद्भुत',
                                       'a', 'funny', 'joke', 'with', 'a', 'payoff'])]
    (root / 'transcript.json').write_text(json.dumps({'words': words}, ensure_ascii=False), encoding='utf-8')
    (root / 'clips.json').write_text('[{"start":0,"end":6},{"start":0.5,"end":6.5}]')
    client = Mock()
    def suggestions(prompt, **kwargs):
        selected = json.loads(prompt)
        number = next(w for w in selected if w['word'] == '50')
        joke = next(w for w in selected if w['word'] == 'joke')
        return {'done': True, 'response': json.dumps({'events': [
            {'word_index': number['word_index'], 'word': '50', 'category': 'ding', 'kind': 'number', 'reason': 'test number'},
            {'word_index': joke['word_index'], 'word': 'joke', 'category': 'meme', 'kind': 'joke', 'reason': 'test funny payoff'}]})}
    client.generate.side_effect = suggestions
    with patch('sfx_plan.SFXClient', return_value=client):
        paths = render_clips(root / 'source.mp4', clips_path=root / 'clips.json',
                             assets_dir=assets, caption_style='colorful', fast=True)
    report = json.loads((root / 'render_report.json').read_text())
    plan = json.loads((root / 'sfx_plan.json').read_text(encoding='utf-8'))
    assert len(paths) == 2 and all(p.stat().st_size > 0 for p in paths)
    assert all(c['crop']['sampled_frames'] <= 8 for c in report['clips'])
    assert all(e['status'] == 'mixed' for c in plan['clips'] for e in c['events'])
    assert all(c['video_codec'] == 'h264' and c['audio_codec'] == 'aac' for c in report['clips'])
    ffmpeg('-ss', '1.1', '-i', str(paths[0]), '-frames:v', '1', str(root / 'telugu.png'))
    ffmpeg('-ss', '2.6', '-i', str(paths[0]), '-frames:v', '1', str(root / 'hindi.png'))
    print(f'PASS: two real H.264/AAC clips, colored Indic captions, looped music and category SFX. {root}')


if __name__ == '__main__':
    main()
