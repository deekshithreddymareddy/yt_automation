"""Does a stock clip really show what a sentence needs? A free check that runs on this PC.

SigLIP 2 (Apache-2.0) scores how well a picture matches a description. Its scores are low in absolute terms
(it is trained as many separate yes/no questions, almost all "no"), so a clip is judged by two things: its raw
score, and how far it beats near-miss descriptions (the same scene with the action swapped: walking for
running). Several frames of the clip are checked, not only the library's flattering thumbnail.
"""
from __future__ import annotations

import io
import re
import threading
from pathlib import Path

import numpy as np

from local_runtime import ROOT

MODEL_DIR = ROOT / 'models' / 'siglip2-base'
SIZE = 224
FLOOR = -4.6  # Raw logit a frame must reach (a raw sigmoid of 0.01).
MARGIN = 1.0  # Logits by which the description must beat every near miss.
BATCH = 32  # Pictures or descriptions scored in one go (archive.py compares a video's photos with all its lines).
ACTIONS = {
    'running': {'run', 'runs', 'running', 'jog', 'jogs', 'jogging', 'sprint', 'sprinting'},
    'walking': {'walk', 'walks', 'walking', 'stroll', 'strolling', 'hike', 'hiking'},
    'standing still': {'stand', 'stands', 'standing'},
    'sitting': {'sit', 'sits', 'sitting', 'seated'},
    'lying down': {'lie', 'lies', 'lying', 'asleep', 'sleeping'},
    'cycling': {'cycle', 'cycling', 'bike', 'biking', 'bicycle'},
    'swimming': {'swim', 'swims', 'swimming'},
}


def clean(text: str) -> str:
    """SigLIP 2 was trained on lower-case text without punctuation: anything else silently lowers its scores."""
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', str(text).lower())).strip()


def fit_ready(folder: Path = MODEL_DIR) -> bool:
    return (Path(folder) / 'model.safetensors').is_file() and (Path(folder) / 'config.json').is_file()


def near_misses(description: str) -> list[str]:
    """The description with its action swapped for each other action (running -> walking, sitting...)."""
    words = clean(description).split()
    misses = []
    for name, group in ACTIONS.items():
        if group & set(words):
            for other in ACTIONS:
                if other != name:
                    misses.append(' '.join(other if word in group else word for word in words))
    return list(dict.fromkeys(misses))


def tag_veto(description: str, tags: str) -> bool:
    """True when the library's tags name a different action and not the wanted one (tagged walking, not running)."""
    wanted_words, tag_words = set(clean(description).split()), set(clean(tags).split())
    wanted = [name for name, group in ACTIONS.items() if group & wanted_words]
    if not wanted:
        return False
    other = any(group & tag_words for name, group in ACTIONS.items() if name not in wanted)
    return other and not any(ACTIONS[name] & tag_words for name in wanted)


class Matcher:
    """Scores pictures against descriptions. Thread-safe; loads once, on the graphics card when there is room."""

    def __init__(self, folder: Path = MODEL_DIR, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if not fit_ready(folder):
            raise RuntimeError('The clip checker is not installed (models/siglip2-base).')
        if device is None:
            free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
            device = 'cuda' if free > 1.5 * 2 ** 30 else 'cpu'
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder))
        self.model = AutoModel.from_pretrained(str(folder), dtype=torch.float16 if device == 'cuda' else torch.float32)
        self.model = self.model.to(device).eval()
        self.scale = self.model.logit_scale.float().exp().item()
        self.bias = self.model.logit_bias.float().item()
        self.lock = threading.Lock()

    def _pixels(self, picture):
        from PIL import Image
        if isinstance(picture, (bytes, bytearray)):
            picture = Image.open(io.BytesIO(picture))
        elif isinstance(picture, np.ndarray):  # A BGR frame from OpenCV.
            picture = Image.fromarray(picture[..., ::-1])
        picture = picture.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return self.torch.from_numpy(np.asarray(picture, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)

    def _unit(self, output):
        vectors = getattr(output, 'pooler_output', output).float().cpu()
        return vectors / vectors.norm(dim=-1, keepdim=True)

    def picture_vectors(self, pictures: list):
        """One unit vector per picture, in batches of BATCH (a whole video's real photos at once would not fit the
        graphics card beside the painter)."""
        torch = self.torch
        out = []
        with self.lock, torch.no_grad():
            for start in range(0, len(pictures), BATCH):
                pixels = torch.stack([self._pixels(picture) for picture in pictures[start:start + BATCH]])
                out.append(self._unit(self.model.get_image_features(pixel_values=pixels.to(self.device, self.model.dtype))))
        return torch.cat(out) if out else torch.zeros((0, 1))

    def text_vectors(self, texts: list[str]):
        """One unit vector per description, in batches of BATCH."""
        torch = self.torch
        out = []
        with self.lock, torch.no_grad():
            for start in range(0, len(texts), BATCH):
                ids = self.tokenizer([clean(text) for text in texts[start:start + BATCH]], padding='max_length',
                                     max_length=64, truncation=True, return_tensors='pt')['input_ids'].to(self.device)
                out.append(self._unit(self.model.get_text_features(input_ids=ids)))
        return torch.cat(out) if out else torch.zeros((0, 1))

    def logits(self, pictures: list, texts: list[str]):
        """[pictures x texts] raw logits."""
        images, words = self.picture_vectors(pictures), self.text_vectors(texts)
        return (images @ words.T * self.scale + self.bias).numpy()

    def judge(self, description: str, frames: list, tags: str = '', misses: list[str] | None = None) -> dict:
        """frames: the thumbnail first, then frames from the part of the clip that will be shown."""
        misses = near_misses(description) if misses is None else [miss for miss in misses if miss]
        table = self.logits(frames, [description, *misses])
        score = table[:, 0]
        margin = score - table[:, 1:].max(axis=1) if misses else np.full(len(score), np.inf)
        passed = (score >= FLOOR) & (margin >= MARGIN)
        share = float(passed.mean())
        vetoed = tag_veto(description, tags)
        return {'fits': bool(passed[0]) and share >= 2 / 3 and not vetoed, 'score': float(np.median(score)),
                'margin': float(np.median(margin)) if misses else None, 'frames_passed': round(share, 2),
                'vetoed': vetoed}


_shared, _shared_lock = None, threading.Lock()


def matcher() -> Matcher | None:
    """The one Matcher of this process, or None when it is not installed."""
    global _shared
    with _shared_lock:
        if _shared is None and fit_ready():
            _shared = Matcher()
        return _shared
