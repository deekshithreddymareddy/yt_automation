"""Hears short voice recordings and writes down every word with its time. A process of its own, so the graphics memory is free
again the moment it ends.

    .venv/Scripts/python.exe tools/hear_lines.py JOB.json      {"files": ["a.wav", ...]}  ->  JOB.out.json
    {"files": [...], "quick": true}: the small ears on the processor. The words are known, only their times are asked; the graphics card stays free.

Each answer: {"text": what was heard, "words": [{"word", "start", "end", "sure"}, ...]}. Offline; nothing leaves the PC.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from local_runtime import offline, prepare_cuda  # noqa: E402


def main() -> None:
    offline()
    job = Path(sys.argv[1])
    asked = json.loads(job.read_text(encoding='utf-8'))
    files, quick = asked['files'], bool(asked.get('quick'))
    if not quick:
        prepare_cuda()
    from faster_whisper import WhisperModel
    place = str(ROOT / 'models' / ('faster-whisper-base' if quick else 'faster-whisper-large-v3'))

    def listen(model, name: str) -> list:
        heard, _ = model.transcribe(name, language='en', beam_size=1 if quick else 5, temperature=0, condition_on_previous_text=False, word_timestamps=True)
        return [word for segment in heard for word in (segment.words or [])]
    try:
        if quick:
            raise ValueError('asked for the processor')
        model, on_card = WhisperModel(place, device='cuda', compute_type='int8_float16', local_files_only=True), True
        listen(model, files[0])
    except (RuntimeError, ValueError) as problem:  # The card is full or missing: slower, the same ears.
        print('On the processor:', str(problem)[:200], file=sys.stderr, flush=True)
        model, on_card = WhisperModel(place, device='cpu', compute_type='int8', cpu_threads=8, local_files_only=True), False
    print('card' if on_card else 'processor', flush=True)
    answers = []
    for name in files:
        words = listen(model, name)
        answers.append({'text': ''.join(word.word for word in words).strip(),
                        'words': [{'word': word.word.strip(), 'start': round(word.start, 3), 'end': round(word.end, 3), 'sure': round(word.probability, 3)}
                                  for word in words]})
        print(len(answers), 'of', len(files), flush=True)
    spare = job.with_suffix('.out.part')
    spare.write_text(json.dumps(answers, ensure_ascii=False), encoding='utf-8')
    spare.replace(job.with_suffix('.out.json'))


if __name__ == '__main__':
    main()
