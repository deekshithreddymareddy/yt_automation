"""Small real photos made large enough for the screen, on this PC and for free (Real-ESRGAN, BSD-3).

Many archive photos are only 640 pixels wide. Stretched over a 1920-pixel video they look like what they are; enlarged with a
small network that knows what edges, stone and grass look like, they look like photos. It runs on the processor (about 5 seconds a
photo), so the graphics card stays with the painter and the voice, and in the film kit's own Python, because the app has no torch.

The network makes detail up. That is fine for a hillside and wrong for a face or a written word, so a photo of a person, a
document, a newspaper or a map is never touched. Anything that goes wrong leaves the photo as it was.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMFY = HERE / '.tools' / 'comfy-longcat' / 'ComfyUI_windows_portable'
PYTHON = COMFY / 'python_embeded' / 'python.exe'
MODELS = tuple(COMFY / 'ComfyUI' / 'models' / 'upscale_models' / name for name in ('realesr-general-x4v3.pth', 'realesr-general-wdn-x4v3.pth'))
SMALL = 1700  # A photo at least this wide is shown as it is.
TINY = 240  # Too little to make a photo from: more would be invented than was there.
WIDE = 2304  # What the studio's camera needs (1.2 times the screen).
KEEP = 0.82  # How much of the enlarged picture is used; the rest is the plain one, so stone stays stone.
LEAVE = ('portrait', 'person', 'document', 'page', 'newspaper', 'map')
log = logging.getLogger(__name__)


def ready() -> bool:
    return PYTHON.is_file() and all(path.is_file() for path in MODELS)


def wanted(records, size, face=None) -> list[Path]:
    """The files of these real pictures that are too small for the screen and may be enlarged. size(path) is (width, height) or None,
    face(path) says whether somebody's face is clearly in it (the archive does not always know)."""
    out = []
    for record in records:
        if record.get('victim') or record.get('is_person') or record.get('people') or str(record.get('kind') or '') in LEAVE:
            continue
        path = Path(str(record.get('file') or ''))
        shape = size(path) if path.is_file() else None
        if shape and TINY <= shape[0] < SMALL and path not in out and not (face is not None and face(path)):
            out.append(path)
    return out


def enlarge(files: list[Path]) -> int:
    """Makes these files larger, each in its own place. How many were made; what fails stays as it was."""
    if not files or not ready():
        return 0
    try:
        result = subprocess.run([str(PYTHON), '-s', str(Path(__file__).resolve()), *map(str, files)], capture_output=True, text=True,
                                timeout=90 + 25 * len(files), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                                | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))
    except (OSError, subprocess.TimeoutExpired):
        log.warning('Small photos could not be enlarged; they are shown as they are', exc_info=True)
        return 0
    made = sum(line.startswith('made ') for line in result.stdout.splitlines())
    if result.returncode or made < len(files):
        log.warning('%s of %s small photos were enlarged: %s', made, len(files), result.stderr[-600:])
    return made


def _work(files: list[str]) -> None:
    """In the film kit's Python."""
    import numpy as np
    from PIL import Image
    from spandrel import ModelLoader
    import torch
    torch.set_num_threads(max(2, (os.cpu_count() or 8) * 3 // 8))
    sharp, clean = (torch.load(path, map_location='cpu', weights_only=True)['params'] for path in MODELS)
    # Half of the network that cleans and half of the one that keeps texture: a scan's dirt goes, its grain does not all go.
    model = ModelLoader().load_from_state_dict({'params': {key: (sharp[key] + clean[key]) / 2 for key in sharp}}).model.eval()
    for name in files:
        try:
            path = Path(name)
            with Image.open(path) as opened:
                picture = opened.convert('RGB')
            pixels = np.asarray(picture).astype(np.float32) / 255
            with torch.inference_mode():
                made = model(torch.from_numpy(pixels).permute(2, 0, 1)[None]).clamp(0, 1)[0].permute(1, 2, 0).numpy()
            if float(np.abs(pixels - pixels.mean(2, keepdims=True)).max()) < 0.03:  # A black-and-white photo stays one.
                made = np.repeat(made.mean(2, keepdims=True), 3, 2)
            size = (WIDE, round(WIDE * picture.height / picture.width)) if picture.width * 4 > WIDE else (picture.width * 4, picture.height * 4)
            large = Image.fromarray((made * 255 + 0.5).astype(np.uint8)).resize(size, Image.LANCZOS)
            large = Image.blend(picture.resize(size, Image.BICUBIC), large, KEEP)
            spare = path.with_name(f'{path.stem}.large{path.suffix}')
            large.save(spare, **({'quality': 95, 'subsampling': 0} if path.suffix.lower() in ('.jpg', '.jpeg') else {}))
            os.replace(spare, path)
            print('made', path.name, flush=True)
        except Exception as problem:  # noqa: BLE001 - the next photo is worth trying
            print(f'{name}: {problem!r}', file=sys.stderr, flush=True)


if __name__ == '__main__':
    _work(sys.argv[1:])
