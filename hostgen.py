"""Film the host once: short clips of him really moving, made on this PC from one photograph.

Wan 2.2 image-to-video 14B (Apache-2.0) with the lightx2v 4-step distillation, as Q4 GGUF files, run in two
passes so that only one of its two 9.7 GB halves is in memory at a time: the first pass sketches the motion of
every clip, the second finishes them. Each clip starts, and is asked to end, on the same photograph, so the
editor can join any two of them without a jump.

    .venv\\Scripts\\python.exe hostgen.py                 # every clip not made yet
    .venv\\Scripts\\python.exe hostgen.py --only talk-open --seeds 3

It takes a long time (minutes per clip) and is done once; the clips are then reused in every video.
Close other programs first: it needs about 13 GB of free memory and the whole graphics card.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path

from local_runtime import ROOT, executable

BASE = ROOT / 'models' / 'wan22-i2v'
GGUF = ROOT / 'models' / 'wan22-i2v-gguf'
HIGH = GGUF / 'high_noise_260412' / 'wan2.2_i2v_A14b_high_noise_lightx2v_4step_720p_260412-Q4_K_M.gguf'
LOW = GGUF / 'low_noise_260412' / 'wan2.2_i2v_A14b_low_noise_lightx2v_4step_720p_260412-Q4_K_M.gguf'
HOST = ROOT / 'assets' / 'host'
WORK = HOST / 'work'
CLIPS = HOST / 'clips'
WIDTH, HEIGHT, FRAMES, RATE = 832, 480, 81, 16  # 5 seconds. 720p does not fit in 8 GB with this model.
BLOCKS = 8  # Transformer blocks on the graphics card at once (of 40).
KEEP = (' He stays seated at the desk and keeps looking into the camera. Static locked-off camera, the studio '
        'background, desk and lighting stay exactly the same. His hands are empty: he holds nothing. Natural, '
        'relaxed, real human movement.')
# One small action each: the 4-step model follows compound actions poorly. Every clip ends at rest.
MOVES = {
    'talk-open': 'The man explains something to the camera, raising both hands from the desk with open palms, '
                 'then lowers them back onto the desk.',
    'talk-right': 'The man makes a point with his right hand, lifting it from the desk and moving it in a small '
                  'explaining gesture, then rests it on the desk again.',
    'talk-left': 'The man gestures with his left hand while explaining, a small open-palm movement, then rests it '
                 'on the desk again.',
    'talk-count': 'The man counts on his fingers while explaining, lifting his hands slightly from the desk, then '
                  'rests them again.',
    'talk-lean': 'The man leans slightly toward the camera as he explains, his hands moving a little on the desk, '
                 'then settles back.',
    'talk-shape': 'The man shapes an idea with both hands in front of his chest, as if holding a small box, then '
                  'rests his hands on the desk.',
    'talk-nod': 'The man nods firmly once while he talks; both hands stay resting on the desk.',
    'idle-breathe': 'The man sits calmly and listens, breathing slowly, blinking naturally.',
    'idle-nod': 'The man nods slowly once, as if agreeing, then stays still.',
    'idle-shift': 'The man shifts his shoulders slightly and tilts his head a little, then settles.',
}


def stay_awake() -> None:
    """Windows must not put the PC to sleep in the middle of hours of rendering. Ends with this program."""
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # Continuous, system required.


def cuda_free_gib() -> float:
    import torch
    return torch.cuda.mem_get_info()[0] / 2 ** 30


def load_still(path: Path):
    from PIL import Image, ImageOps
    return ImageOps.fit(Image.open(path).convert('RGB'), (WIDTH, HEIGHT), Image.LANCZOS)


def encode(prompts: dict[str, str]) -> dict:
    """UMT5-XXL reads every prompt once; the readings are kept on disk and the 11 GB reader is freed."""
    import torch
    from diffusers import WanImageToVideoPipeline
    from transformers import UMT5EncoderModel
    store = WORK / 'embeds.pt'
    saved = torch.load(store) if store.is_file() else {}
    missing = {name: text for name, text in prompts.items() if saved.get(name, {}).get('text') != text}
    if missing:
        reader = UMT5EncoderModel.from_pretrained(str(BASE), subfolder='text_encoder', dtype=torch.bfloat16,
                                                  device_map='auto', max_memory={0: '6GiB', 'cpu': '10GiB'})
        pipe = WanImageToVideoPipeline.from_pretrained(str(BASE), text_encoder=reader, transformer=None,
                                                       transformer_2=None, vae=None)
        with torch.no_grad():
            for name, text in missing.items():
                embeds = pipe.encode_prompt(text, do_classifier_free_guidance=False, max_sequence_length=512,
                                            device=torch.device('cuda'))[0].cpu()
                saved[name] = {'text': text, 'embeds': embeds}
        torch.save(saved, store)
        del pipe, reader
        gc.collect()
        torch.cuda.empty_cache()
    return {name: saved[name]['embeds'] for name in prompts}


def make_pipe():
    import torch
    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanImageToVideoPipeline

    class FixedSigmaEuler(FlowMatchEulerDiscreteScheduler):
        """lightx2v's own 4-step schedule: with shift 5, steps 1000/750/500/250 become t = 1000, 937, 833, 625."""
        fixed = (1.0, 0.75, 0.5, 0.25)

        def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
            super().set_timesteps(sigmas=list(self.fixed), device=device)

    vae = AutoencoderKLWan.from_pretrained(str(BASE), subfolder='vae', dtype=torch.float32).to('cuda')
    vae.enable_tiling()
    pipe = WanImageToVideoPipeline.from_pretrained(str(BASE), vae=vae, text_encoder=None, tokenizer=None,
                                                   transformer=None, transformer_2=None)
    pipe.scheduler = FixedSigmaEuler(shift=5.0)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def expert(path: Path, subfolder: str):
    import torch
    from diffusers import GGUFQuantizationConfig, WanTransformer3DModel
    # config and subfolder are needed: without them a 36-channel file is taken for Wan 2.1.
    model = WanTransformer3DModel.from_single_file(
        str(path), quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        config=str(BASE), subfolder=subfolder, dtype=torch.bfloat16)
    model.enable_group_offload(onload_device=torch.device('cuda'), offload_device=torch.device('cpu'),
                               offload_type='block_level', num_blocks_per_group=BLOCKS)
    return model


def finish(raw: Path, output: Path) -> None:
    """832x480 at 16 frames a second -> 1920x1080 at 30: motion-interpolated, enlarged, gently sharpened."""
    subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(raw),
                    '-vf', "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
                           "scale=1920:1108:flags=lanczos,crop=1920:1080,unsharp=5:5:0.6:3:3:0,format=yuv420p",
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-an', str(output)], check=True, timeout=900)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--still', default=str(HOST / 'master.png'), help='The host photograph.')
    parser.add_argument('--only', nargs='*', help='Make only these clips (names from MOVES).')
    parser.add_argument('--seeds', type=int, default=2, help='Takes of each clip, to choose the best by eye.')
    parser.add_argument('--first-seed', type=int, default=11)
    args = parser.parse_args()
    import torch
    from diffusers.utils import export_to_video
    if not torch.cuda.is_available():
        raise SystemExit('An NVIDIA graphics card is needed.')
    if cuda_free_gib() < 6.5:
        raise SystemExit(f'Only {cuda_free_gib():.1f} GiB of the graphics card is free: close what is using it.')
    for path in (HIGH, LOW, BASE / 'model_index.json'):
        if not path.is_file():
            raise SystemExit(f'Missing {path}: the video model is not fully downloaded.')
    WORK.mkdir(parents=True, exist_ok=True)
    CLIPS.mkdir(parents=True, exist_ok=True)
    stay_awake()
    moves = {name: text for name, text in MOVES.items() if not args.only or name in args.only}
    jobs = [(name, seed) for name in moves for seed in range(args.first_seed, args.first_seed + args.seeds)]
    jobs = [(name, seed) for name, seed in jobs if not (WORK / f'{name}-s{seed}.mp4').is_file()]
    if not jobs:
        print('Every clip is made already.')
        return 0
    still = load_still(Path(args.still))
    began = time.perf_counter()
    embeds = encode({name: text + KEEP for name, text in moves.items()})
    print(f'Prompts read in {time.perf_counter() - began:.0f} s', flush=True)
    pipe = make_pipe()
    common = dict(image=still, last_image=still, height=HEIGHT, width=WIDTH, num_frames=FRAMES, guidance_scale=1.0)

    def half(name: str, seed: int) -> Path:
        return WORK / f'{name}-s{seed}.half.pt'

    def stop_after_two(p, step, timestep, kwargs):
        if step == 1:
            p._interrupt = True  # The first pass does only the two high-noise steps.
        return {}

    todo = [(name, seed) for name, seed in jobs if not half(name, seed).is_file()]
    if todo:
        started = time.perf_counter()
        pipe.transformer = expert(HIGH, 'transformer')
        print(f'High-noise half loaded in {time.perf_counter() - started:.0f} s', flush=True)
        pipe.scheduler.fixed = (1.0, 0.75, 0.5, 0.25)
        for name, seed in todo:
            started = time.perf_counter()
            latents = pipe(prompt_embeds=embeds[name].to('cuda'), num_inference_steps=4,
                           generator=torch.Generator('cpu').manual_seed(seed), output_type='latent',
                           callback_on_step_end=stop_after_two, **common).frames.cpu()
            torch.save(latents, half(name, seed))
            print(f'pass 1 {name} seed {seed}: {time.perf_counter() - started:.0f} s, '
                  f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True)
        pipe.transformer = None
        gc.collect()
        torch.cuda.empty_cache()
    started = time.perf_counter()
    pipe.transformer_2 = expert(LOW, 'transformer_2')
    print(f'Low-noise half loaded in {time.perf_counter() - started:.0f} s', flush=True)
    pipe.scheduler.fixed = (0.5, 0.25)
    for name, seed in jobs:
        started = time.perf_counter()
        frames = pipe(prompt_embeds=embeds[name].to('cuda'), num_inference_steps=2, latents=torch.load(half(name, seed)).to('cuda'),
                      output_type='np', **common).frames[0]
        raw = WORK / f'{name}-s{seed}.raw.mp4'
        export_to_video(list(frames), str(raw), fps=RATE)
        finish(raw, WORK / f'{name}-s{seed}.mp4')
        print(f'pass 2 {name} seed {seed}: {time.perf_counter() - started:.0f} s', flush=True)
    (WORK / 'made.json').write_text(json.dumps({'moves': moves, 'jobs': jobs}, indent=1), encoding='utf-8')
    print(f'All done in {(time.perf_counter() - began) / 60:.1f} min. Choose the best take of each clip and copy '
          f'it to {CLIPS} as <name>.mp4.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
