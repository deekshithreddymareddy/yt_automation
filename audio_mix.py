"""FFmpeg input/filter construction for normalized speech, ducked music and SFX."""
from pathlib import Path

SFX_GAIN = {'low': 0.12, 'medium': 0.20, 'high': 0.30}
FORMAT = 'aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo'
# A real true-peak limiter (as longedit.true_peak_limiter): limited at 4x the sample rate, where the peaks between
# samples show, to -1.5 dBFS, so the AAC file measures at or under -1 dBTP.
TRUE_PEAK_LIMITER = 'aresample=192000,alimiter=limit=0.84:level=false:latency=true,aresample=48000'


def audio_mix(plan: dict, duration: float, speech_filter: str, level: str,
              *, source_label='[0:a:0]', input_index=1) -> tuple[list[str], list[str]]:
    """Input zero is source media; all delays are clip-relative, in milliseconds."""
    inputs, graph, labels = [], [], ['[speech]']
    base = f'{source_label}atrim=duration={duration},asetpts=PTS-STARTPTS,{FORMAT},{speech_filter}'
    music = plan.get('music_file')
    graph.append(base + ('[voice]' if music else '[speech]'))
    index = input_index
    if music:
        inputs += ['-stream_loop', '-1', '-i', str(Path(music).resolve())]
        graph += ['[voice]asplit=2[speech][sidechain]',
                  f'[{index}:a:0]atrim=duration={duration},asetpts=PTS-STARTPTS,{FORMAT},'
                  'loudnorm=I=-26:TP=-6:LRA=11,volume=0.35[bed]',
                  '[bed][sidechain]sidechaincompress=threshold=0.025:ratio=10:attack=10:release=300[ducked]']
        labels.append('[ducked]')
        index += 1
    for event in plan.get('events', []):
        if not event.get('file') or event.get('status') == 'skipped':
            continue
        inputs += ['-i', str(Path(event['file']).resolve())]
        delay = round(event['time'] * 1000)
        length = min(event.get('duration', .3), duration - event['time'])
        label = f'[sfx{index}]'
        graph.append(f'[{index}:a:0]atrim=duration={length},asetpts=PTS-STARTPTS,{FORMAT},'
                     f'loudnorm=I=-20:TP=-3:LRA=7,volume={SFX_GAIN[level]},'
                     f'afade=t=out:st={max(0, length - .12)}:d=0.12,adelay={delay}:all=1{label}')
        labels.append(label)
        index += 1
    graph.append(''.join(labels) + f'amix=inputs={len(labels)}:duration=first:normalize=0:dropout_transition=0,'
                 f'{TRUE_PEAK_LIMITER},atrim=duration={duration}[mixed]')
    return inputs, ['-filter_complex', ';'.join(graph), '-map', '[mixed]']
