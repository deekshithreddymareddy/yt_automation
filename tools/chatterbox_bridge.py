"""Chatterbox TTS for yt_shorts. It runs in its own environment (.tools/tts-venv); the app's .venv never imports it.

voice.py starts it as `python tools/chatterbox_bridge.py --serve` and talks to it over stdin and stdout, one JSON
object per line:

  {"id": 1, "op": "load", "settings": {...}}
      -> {"id": 1, "ok": true, "device": "cuda", "load_seconds": 9.1}
  {"id": 2, "op": "speak", "settings": {...}, "items": [{"text": "...", "out": "C:/.../0000.wav", "max_seconds": 9}]}
      -> {"id": 2, "done": 1, "of": 1, "seconds": 3.2}    (one progress line per finished item, then:)
      -> {"id": 2, "ok": true, "device": "cuda", "items": [{"out": "...", "seconds": 3.2, "took": 1.1, "retried": false}]}
  {"id": 3, "op": "quit"}

A failed request answers {"id": ..., "ok": false, "error": "..."} and the bridge keeps serving.
`python tools/chatterbox_bridge.py --job job.json` runs one speak job ({"settings": ..., "items": ...}) and prints
its answer, for checks by hand.

settings: backend (chatterbox, or tone: test tones that need no model), model (standard | turbo), model_dir,
device (auto | cuda | cpu; auto takes the GPU only when min_free_gb is free), reference (a WAV to copy the voice
from, or "" for the model's own voice), exaggeration, cfg_weight, temperature and seed (the same seed for every
line, so a line always sounds the same).
"""
from __future__ import annotations

import array
import json
import math
import os
import sys
import time
import traceback
import wave


def write_wav(path: str, samples, rate: int) -> None:
    """16-bit mono WAV from floats in [-1, 1] (a numpy array or any sequence)."""
    if hasattr(samples, 'clip'):  # numpy, in the Chatterbox environment
        frames = (samples.clip(-1.0, 1.0) * 32767).astype('<i2').tobytes()
    else:
        data = array.array('h', (int(max(-1.0, min(1.0, float(value))) * 32767) for value in samples))
        if sys.byteorder != 'little':
            data.byteswap()
        frames = data.tobytes()
    with wave.open(path, 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(frames)


class ToneBackend:
    """Test tones in place of speech: the protocol can be checked without torch or a model."""

    device = 'test'
    rate = 24000

    def load(self, settings: dict) -> None:
        return None

    def speak(self, text: str, out: str, settings: dict, seed: int) -> float:
        time.sleep(float(settings.get('delay', 0)))  # Tests stand in for a slow model with this.
        seconds = max(0.3, 0.05 * len(text))
        count = int(seconds * self.rate)
        pitch = 180 + seed % 7 * 10
        write_wav(out, (0.4 * math.sin(2 * math.pi * pitch * index / self.rate) for index in range(count)), self.rate)
        return seconds


class ChatterboxBackend:
    """The Chatterbox model, loaded once and kept for every request."""

    def __init__(self):
        self.model = None
        self.key = None
        self.device = None
        self.builtin = None
        self.conditioned = None

    @staticmethod
    def pick_device(torch, settings: dict) -> str:
        wanted = str(settings.get('device') or 'auto').lower()
        if wanted == 'cpu' or not torch.cuda.is_available():
            return 'cpu'
        if wanted == 'cuda':
            return 'cuda'
        free, _total = torch.cuda.mem_get_info()
        return 'cuda' if free / 1e9 >= float(settings.get('min_free_gb', 3.0)) else 'cpu'

    def room(self, settings: dict) -> str:
        import torch
        return self.pick_device(torch, settings)

    @staticmethod
    def tidy() -> None:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()

    def load(self, settings: dict, device: str | None = None) -> None:
        import torch
        device = device or self.pick_device(torch, settings)
        key = (settings.get('model', 'standard'), str(settings.get('model_dir')), device)
        if self.model is not None and self.key == key:
            return
        if self.model is not None:
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if settings.get('model') == 'turbo':
            from chatterbox.tts_turbo import ChatterboxTurboTTS as Model
        else:
            from chatterbox.tts import ChatterboxTTS as Model
        self.model = Model.from_local(settings['model_dir'], device)
        self.key, self.device, self.builtin, self.conditioned = key, device, self.model.conds, None

    def condition(self, settings: dict) -> None:
        """The voice to copy: the reference clip once per clip and exaggeration, else the model's own voice."""
        turbo = settings.get('model') == 'turbo'
        reference = str(settings.get('reference') or '')
        exaggeration = 0.0 if turbo else float(settings.get('exaggeration', 0.5))
        key = (reference, exaggeration)
        if key == self.conditioned:
            return
        if reference:
            self.model.prepare_conditionals(reference, exaggeration=exaggeration)
        else:
            if self.builtin is None:
                raise RuntimeError('this model has no voice of its own: give a reference clip')
            self.model.conds = self.builtin
        self.conditioned = key

    def speak(self, text: str, out: str, settings: dict, seed: int) -> float:
        import torch
        torch.manual_seed(seed)
        if self.device == 'cuda':
            torch.cuda.manual_seed_all(seed)
        options = {'temperature': float(settings.get('temperature', 0.8))}
        if settings.get('model') != 'turbo':
            options.update(exaggeration=float(settings.get('exaggeration', 0.5)),
                           cfg_weight=float(settings.get('cfg_weight', 0.5)))
        wav = self.model.generate(text, **options)
        samples = wav.squeeze(0).float().cpu().numpy()
        write_wav(out, samples, self.model.sr)
        return len(samples) / self.model.sr


BACK = 4   # Times within one request that a voice pushed off the graphics card moves back to it.


def out_of_memory(exc: BaseException) -> bool:
    return type(exc).__name__ == 'OutOfMemoryError' or 'out of memory' in str(exc).lower()


class Bridge:
    def __init__(self):
        self.backends = {}

    def backend(self, settings: dict):
        name = settings.get('backend', 'chatterbox')
        if name not in self.backends:
            if name == 'tone':
                self.backends[name] = ToneBackend()
            elif name == 'chatterbox':
                self.backends[name] = ChatterboxBackend()
            else:
                raise ValueError(f'unknown backend {name!r}')
        return self.backends[name]

    def ready(self, settings: dict):
        backend = self.backend(settings)
        began = time.monotonic()
        backend.load(settings)
        if isinstance(backend, ChatterboxBackend):
            backend.condition(settings)
        return backend, time.monotonic() - began

    def handle(self, message: dict, progress=None) -> dict:
        op = message.get('op')
        settings = message.get('settings') or {}
        if op == 'load':
            backend, took = self.ready(settings)
            return {'device': backend.device, 'load_seconds': round(took, 2)}
        if op != 'speak':
            raise ValueError(f'unknown op {op!r}')
        backend, _took = self.ready(settings)
        seed = int(settings.get('seed', 1959))
        answers, items, returns = [], message.get('items') or [], BACK
        for item in items:
            began = time.monotonic()
            if returns and self.back_to_card(backend, settings):
                returns -= 1
            seconds = self.say(backend, item['text'], item['out'], settings, seed)
            retried = False
            limit = float(item.get('max_seconds') or 0)
            if limit and seconds > limit:
                # A glitch (a loop, a long hum, babble after the words): once more with the next seed.
                seconds = self.say(backend, item['text'], item['out'], settings, seed + 1)
                retried = True
            answers.append({'out': item['out'], 'seconds': round(seconds, 3),
                            'took': round(time.monotonic() - began, 3), 'retried': retried})
            if progress is not None:
                progress({'done': len(answers), 'of': len(items), 'seconds': round(seconds, 3)})
        return {'device': backend.device, 'items': answers}

    @staticmethod
    def back_to_card(backend, settings: dict) -> bool:
        """A full card sent the voice to the processor, ten times slower, and it stayed there for the rest of the chapter: it looks
        before every line whether the card has room again. True when it moved back."""
        if not isinstance(backend, ChatterboxBackend) or backend.device != 'cpu' or str(settings.get('device') or 'auto').lower() == 'cpu' \
                or backend.room(settings) != 'cuda':
            return False
        print('Chatterbox: the GPU has room again; moving back to it.', file=sys.stderr)
        try:
            backend.load(settings, device='cuda')
        except Exception as exc:  # noqa: BLE001
            if not out_of_memory(exc):
                raise
            backend.load(settings, device='cpu')
        backend.condition(settings)
        return True

    @staticmethod
    def say(backend, text: str, out: str, settings: dict, seed: int) -> float:
        for again in (True, False):
            try:
                return backend.speak(text, out, settings, seed)
            except Exception as exc:  # noqa: BLE001
                if not (isinstance(backend, ChatterboxBackend) and backend.device == 'cuda' and out_of_memory(exc)):
                    raise
            if again:   # Often it is only what the last lines left behind.
                backend.tidy()
        # The graphics card is full (another job took it): carry on on the processor.
        print('Chatterbox: the GPU is out of memory; moving to the CPU.', file=sys.stderr)
        backend.load(settings, device='cpu')
        backend.condition(settings)
        return backend.speak(text, out, settings, seed)


def serve() -> int:
    # The answers get stdout to themselves: anything the libraries print goes to stderr (the log).
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    bridge = Bridge()
    for raw in sys.stdin.buffer:
        try:
            message = json.loads(raw.decode('utf-8', 'replace'))
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        if message.get('op') == 'quit':
            protocol.write(json.dumps({'id': message.get('id'), 'ok': True}) + '\n')
            break
        def progress(note, ident=message.get('id')):
            protocol.write(json.dumps({'id': ident, **note}) + '\n')
            protocol.flush()

        try:
            reply = {'id': message.get('id'), 'ok': True, **bridge.handle(message, progress)}
        except Exception as exc:  # noqa: BLE001 - the answer says what failed; the bridge keeps serving.
            traceback.print_exc(file=sys.stderr)
            reply = {'id': message.get('id'), 'ok': False, 'error': f'{type(exc).__name__}: {exc}'[:500]}
        protocol.write(json.dumps(reply) + '\n')
        protocol.flush()
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ['--serve']:
        return serve()
    if len(argv) == 2 and argv[0] == '--job':
        with open(argv[1], encoding='utf-8') as stream:
            job = json.load(stream)
        reply = Bridge().handle({'op': 'speak', **job})
        print(json.dumps(reply, indent=1))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
