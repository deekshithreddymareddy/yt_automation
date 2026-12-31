"""Puts the trained LoRA part into the full 16-bit model, one weight file at a time, so 23 GB of memory is plenty.

    .tools/train-venv/Scripts/python.exe tools/train/merge.py BASE_FOLDER ADAPTER_FOLDER OUT_FOLDER

Why not peft's own merge: it holds the whole 15 GB model in memory. Why merge at all: Ollama (0.40) refuses LoRA adapters with
"LoRA adapters are no longer supported", so the model has to be whole. Needs only torch and safetensors.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys


# Kinds of LoRA whose merge is not simply "B times A". train.py makes none of them.
ODD = ('use_dora', 'fan_in_fan_out', 'rank_pattern', 'alpha_pattern', 'modules_to_save', 'lora_bias', 'layer_replication', 'use_qalora',
       'trainable_token_indices', 'loftq_config', 'velora_config', 'alora_invocation_tokens', 'use_bdlora', 'arrow_config', 'kasa_config')


def pairs(adapter: Path) -> tuple[dict, float]:
    """{weight name in the base: (A, B)} and the scale. Every kind of adapter this file does not understand is refused."""
    from safetensors.torch import load_file
    config = json.loads((adapter / 'adapter_config.json').read_text(encoding='utf-8'))
    odd = [key for key in ODD if config.get(key)]
    if config.get('peft_type') != 'LORA' or odd or config.get('bias', 'none') != 'none':
        raise ValueError(f'this adapter was not made by train.py: {odd or config.get("peft_type")}')
    scale = config['lora_alpha'] / (config['r'] ** 0.5 if config.get('use_rslora') else config['r'])
    halves: dict[str, dict] = {}
    for name, tensor in load_file(adapter / 'adapter_model.safetensors').items():
        weight, half = name.removeprefix('base_model.model.').rsplit('.lora_', 1)
        halves.setdefault(weight + '.weight', {})[half[0]] = tensor
    if not halves or any(set(both) != {'A', 'B'} for both in halves.values()):
        raise ValueError('the adapter is not whole')
    return {name: (both['A'], both['B']) for name, both in halves.items()}, scale


def merge(base: Path, adapter: Path, out: Path) -> int:
    from safetensors import safe_open
    from safetensors.torch import save_file
    parts, scale = pairs(adapter)
    if out.resolve() == base.resolve():
        raise ValueError('the merged model needs its own folder')
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for file in sorted(base.glob('*.safetensors')):
        weights = {}
        with safe_open(file, framework='pt') as opened:
            for name in opened.keys():
                tensor = opened.get_tensor(name)
                if name in parts:
                    a, b = parts[name]
                    change = (b.float() @ a.float()) * scale
                    if change.shape != tensor.shape:
                        raise ValueError(f'{name}: the adapter belongs to another model')
                    tensor = (tensor.float() + change).to(tensor.dtype)
                    done.add(name)
                weights[name] = tensor.contiguous()
        save_file(weights, out / file.name, metadata={'format': 'pt'})
        print(f'{file.name}: done')
    if done != set(parts):
        raise ValueError(f'{len(set(parts) - done)} trained weights are not in this base model')
    for file in base.iterdir():
        if file.is_file() and file.suffix != '.safetensors' and not file.name.startswith('.'):
            shutil.copyfile(file, out / file.name)
    return len(done)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    print(f'{merge(*map(Path, sys.argv[1:]))} weights changed. Next: merge_and_export.md, step 2.')
