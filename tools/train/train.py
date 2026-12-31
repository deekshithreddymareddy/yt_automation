"""Fine-tunes the style rewriter with QLoRA on this laptop's 8 GB graphics card. Stop it at any time; run it again and it goes on.

Runs ONLY in its own environment (.tools/train-venv, see README.md), never in the app's. From the yt_shorts folder:

    .tools/train-venv/Scripts/python.exe tools/train/train.py --check      # is everything there? loads nothing
    .tools/train-venv/Scripts/python.exe tools/train/train.py --probe      # a few steps: does it fit, and how long will it take?
    .tools/train-venv/Scripts/python.exe tools/train/train.py              # train (or go on after a stop)
    .tools/train-venv/Scripts/python.exe tools/train/train.py --stop-at 07:00

To stop: Ctrl+C, or make an empty file called STOP in the run folder; it saves first when it can. Exit codes: 0 finished,
2 stopped early (run again to go on), 1 something is missing or wrong.

Why it is built like this (8 GB, Windows):
  - The model is read in 4 bits (nf4, double) and only a small LoRA part is trained.
  - peft's prepare_model_for_kbit_training is NOT used: it turns every 16-bit weight into 32 bits, and on Qwen2.5-7B the word
    table and the output layer alone would grow by 2.2 GB. prepare() below does the parts we need.
  - The output layer is only computed for the answer's words. Over a whole row of 896 words it costs 0.5 GB per copy.
  - The 7B's word table (1.1 GB, never trained) stays in normal memory.
  - The memory cap makes a too-big run fail at once. Without it Windows quietly moves graphics memory to normal memory and the
    run goes on many times slower.
  - "adamw_bnb_8bit" and not the "paged" one: NVIDIA documents that Windows cannot move managed memory to the card on demand.
  - Workers 0, no torch.compile: both are trouble on native Windows and win nothing here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import job

APP = HERE.parents[1]
DATASET = APP / '.tools' / 'train-data' / 'dataset'
RUNS = APP / '.tools' / 'train-runs'
MODELS_DIR = APP / '.tools' / 'train-models'

SETTINGS = {
    'rank': 16, 'alpha': 16, 'dropout': 0.05, 'learning_rate': 1e-4, 'epochs': 3, 'batch': 1, 'accumulate': 8,
    'save_every': 20, 'patience': 3, 'seed': 7, 'memory_share': 0.93, 'owner_weight': 3,
}
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
PACKAGES = {'torch': '2.9.1', 'transformers': '5.27.1', 'peft': '0.22.0', 'bitsandbytes': '0.51.0', 'accelerate': '1.16.0'}


# ----- what needs no graphics card -------------------------------------------------------------------------------------------

def load_rows(file: Path, owner_weight: int = 1) -> list[dict]:
    """Rows of one part. The owner's own voice counts more: their rows come back owner_weight times (training part only)."""
    rows = [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines() if line.strip()]
    for row in rows:
        if not all(str(row.get(key) or '').strip() for key in ('plain', 'spoken', 'source', 'licence')):
            raise ValueError(f"{file.name}: row {row.get('id')} has no text, source or licence; build the dataset again")
    return [row for row in rows for _ in range(owner_weight if row.get('speaker', '').endswith('/owner') else 1)]


def encode(tokenizer, row: dict, max_len: int) -> dict | None:
    """Token ids, and labels only on the answer: the model learns to talk, not to repeat the question. None = too long.
    A row is never cut: half an answer would teach it to stop in the middle."""
    said = tokenizer.apply_chat_template(job.messages(row['plain']), tokenize=False, add_generation_prompt=True)
    question = tokenizer(said, add_special_tokens=False)['input_ids']
    answer = tokenizer(row['spoken'].strip(), add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
    if len(question) + len(answer) > max_len:
        return None
    return {'input_ids': question + answer, 'labels': [-100] * len(question) + answer}


def collate(rows: list[dict], pad: int) -> dict:
    import torch
    size = max(len(row['input_ids']) for row in rows)
    fill = lambda key, value: torch.tensor([row[key] + [value] * (size - len(row[key])) for row in rows])
    mask = torch.tensor([[1] * len(row['input_ids']) + [0] * (size - len(row['input_ids'])) for row in rows])
    return {'input_ids': fill('input_ids', pad), 'attention_mask': mask, 'labels': fill('labels', -100)}


def answer_loss(model, inputs: dict, items=None):
    """The usual next-word loss, but the output layer only runs where an answer word has to be guessed."""
    import torch
    labels = inputs['labels'][:, 1:]
    wanted = (labels != -100).any(0).nonzero().squeeze(1)
    out = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'], logits_to_keep=wanted, use_cache=False)
    logits = out.logits.float()
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels[:, wanted].reshape(-1), ignore_index=-100,
                                             reduction='sum')
    return loss / (items if items is not None else (labels != -100).sum()), out


def stop_time(text: str | None, now: dt.datetime | None = None) -> dt.datetime | None:
    if not text:
        return None
    now = now or dt.datetime.now()
    hour, minute = map(int, text.split(':'))
    when = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return when if when > now else when + dt.timedelta(days=1)


def last_checkpoint(run: Path) -> Path | None:
    """The newest checkpoint that was written to the end. A stop in the middle of a save leaves one without trainer_state.json."""
    found = [path for path in run.glob('checkpoint-*') if path.name.split('-')[-1].isdigit() and (path / 'trainer_state.json').is_file()
             and any(path.glob('*.safetensors'))]
    return max(found, key=lambda path: int(path.name.split('-')[-1]), default=None)


def finished_run(run: Path) -> bool:
    """A run that ended by itself must not be trained further by accident: it stopped because more made it worse."""
    try:
        return bool(json.loads((run / 'result.json').read_text(encoding='utf-8'))['finished'])
    except (OSError, ValueError, KeyError):
        return False


def look(model: str, dataset: Path) -> list[str]:
    """What stands in the way, in plain words. Loads no model."""
    problems = []
    for name, version in PACKAGES.items():
        try:
            have = importlib.metadata.version(name)
            if have.split('+')[0] != version:
                problems.append(f'{name} is {have}; this kit was written for {version}')
        except importlib.metadata.PackageNotFoundError:
            problems.append(f'{name} is not installed (README.md, step 1)')
    for part in ('train', 'check'):
        if not (dataset / f'{part}.jsonl').is_file() or not (dataset / f'{part}.jsonl').stat().st_size:
            problems.append(f'{part}.jsonl is missing or empty (run build_dataset.py)')
    folder = MODELS_DIR / job.MODELS[model]['repo'].split('/')[1]
    if not (folder / 'config.json').is_file() or not any(folder.glob('*.safetensors')):
        problems.append(f"the model is not in {folder} ({job.MODELS[model]['download_gb']} GB, README.md, step 2)")
    if shutil.disk_usage(APP).free < 60e9:
        problems.append('less than 60 GB free on the disk (the export needs about 50)')
    try:
        free = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True,
                                  text=True, timeout=20).stdout.split()[0])
        if free < 7400:
            problems.append(f'only {free} MB of graphics memory is free: close the app, Ollama ("ollama stop qwen2.5:7b") and games')
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        problems.append('nvidia-smi does not answer: no NVIDIA card or driver')
    return problems


# ----- the model ---------------------------------------------------------------------------------------------------------------

def prepare(model, embed_on_cpu: bool = False):
    """Freeze, activation checkpointing on, and (7B) the word table in normal memory. Nothing grows to 32 bits: it is all frozen."""
    for weight in model.parameters():
        weight.requires_grad = False
    if embed_on_cpu:
        table = model.get_input_embeddings()
        device = table.weight.device
        table.to('cpu')
        table.register_forward_pre_hook(lambda _, given: (given[0].to('cpu'), *given[1:]))
        table.register_forward_hook(lambda _, given, out: out.to(device))
    model.config.use_cache = False
    model.activation_checkpointing_enable({'use_reentrant': False})
    model.enable_input_require_grads()
    return model


def open_model(folder: Path, embed_on_cpu: bool, settings: dict):
    """The 4-bit base with an empty LoRA part. Only this function needs bitsandbytes, peft and the graphics card."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise SystemExit('torch sees no graphics card. Is it the cu128 build? (README.md, step 1)')
    torch.cuda.set_per_process_memory_fraction(settings['memory_share'])
    four = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(folder, quantization_config=four, dtype=torch.bfloat16, device_map={'': 0},
                                                attn_implementation='sdpa', local_files_only=True)
    return get_peft_model(prepare(base, embed_on_cpu), LoraConfig(
        r=settings['rank'], lora_alpha=settings['alpha'], lora_dropout=settings['dropout'], target_modules=TARGETS, task_type='CAUSAL_LM'))


# ----- training ----------------------------------------------------------------------------------------------------------------

def make_trainer(model, tokenizer, train: list[dict], held_out: list[dict], run: Path, settings: dict, *, cpu: bool = False,
                 optim: str = 'adamw_bnb_8bit', stop_at: dt.datetime | None = None, max_steps: int = -1):
    from transformers import EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments

    class Spoken(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, out = answer_loss(model, inputs, num_items_in_batch)
            self.loss_is_scaled_for_ga = num_items_in_batch is not None       # Tells the Trainer not to divide it again.
            return (loss, out) if return_outputs else loss

    class Stopper(TrainerCallback):
        """The STOP file and the clock. It saves, so the next run goes on from here."""
        asked = False

        def on_step_end(self, args, state, control, **kwargs):
            if (run / 'STOP').exists() or (stop_at and dt.datetime.now() >= stop_at):
                Stopper.asked = self.asked = True
                control.should_save = control.should_training_stop = True
            return control

    steps = math.ceil(len(train) / settings['batch'] / settings['accumulate'])
    every = max(1, min(settings['save_every'], steps))
    probe = max_steps > 0
    arguments = TrainingArguments(
        output_dir=str(run), num_train_epochs=settings['epochs'], max_steps=max_steps, per_device_train_batch_size=settings['batch'],
        per_device_eval_batch_size=1, gradient_accumulation_steps=settings['accumulate'], learning_rate=settings['learning_rate'],
        lr_scheduler_type='cosine', warmup_steps=max(1, round(0.05 * steps * settings['epochs'])), weight_decay=0.01, max_grad_norm=1.0,
        optim=optim, bf16=not cpu, use_cpu=cpu, logging_steps=max(1, every // 4), eval_strategy='no' if probe else 'steps',
        save_strategy='no' if probe else 'steps', eval_steps=every, save_steps=every, save_total_limit=2, load_best_model_at_end=not probe,
        metric_for_best_model='eval_loss', greater_is_better=False, prediction_loss_only=True, remove_unused_columns=False,
        label_names=['labels'], dataloader_num_workers=0, report_to=[], seed=settings['seed'], data_seed=settings['seed'],
        disable_tqdm=cpu)            # Activation checkpointing is not named here: prepare() has switched it on.
    stopper = Stopper()
    trainer = Spoken(model=model, args=arguments, train_dataset=train, eval_dataset=held_out,
                     data_collator=lambda rows: collate(rows, tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id),
                     callbacks=[stopper] + ([] if probe else [EarlyStoppingCallback(settings['patience'], 0.002)]))
    trainer.stopper = stopper
    return trainer


def run_training(trainer, run: Path) -> dict:
    """Trains or goes on. Returns what happened; the best LoRA part is in run/adapter."""
    before = last_checkpoint(run)
    if before:
        print(f'Going on from {before.name}.')
    (run / 'STOP').unlink(missing_ok=True)
    trainer.train(resume_from_checkpoint=str(before) if before else None)
    state = trainer.state
    finished = not trainer.stopper.asked
    losses = [round(row['eval_loss'], 4) for row in state.log_history if 'eval_loss' in row]
    result = {'finished': finished, 'step': state.global_step, 'planned_steps': state.max_steps, 'held_out_loss': losses,
              'best': round(state.best_metric, 4) if state.best_metric is not None else None,
              'stopped_early_because': None if finished and state.global_step >= state.max_steps
              else 'the held-out people stopped getting better' if finished else 'you asked for it'}
    if finished:
        trainer.save_model(str(run / 'adapter'))
    (run / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', choices=sorted(job.MODELS), default='7b')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--name', default='', help='name of this run; another name starts from zero')
    parser.add_argument('--check', action='store_true', help='only say what is missing')
    parser.add_argument('--probe', action='store_true', help='a few steps on the longest rows: memory and time')
    parser.add_argument('--stop-at', metavar='HH:MM', help='save and stop at this time')
    parser.add_argument('--max-len', type=int, help='longest row in tokens (default: safe for 8 GB)')
    parser.add_argument('--rank', type=int, help='size of the LoRA part; 8 saves memory')
    options = parser.parse_args(argv)
    problems = look(options.model, options.dataset)
    if problems or options.check:
        print('\n'.join(f'- {problem}' for problem in problems) or 'Everything is there.')
        return int(bool(problems))

    from transformers import AutoTokenizer, set_seed
    choice, settings = job.MODELS[options.model], {**SETTINGS, **({'rank': options.rank, 'alpha': options.rank} if options.rank else {})}
    folder, max_len = MODELS_DIR / choice['repo'].split('/')[1], options.max_len or choice['max_len']
    set_seed(settings['seed'])
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    parts = {}
    for part, weight in (('train', settings['owner_weight']), ('check', 1)):
        rows = [encode(tokenizer, row, max_len) for row in load_rows(options.dataset / f'{part}.jsonl', weight)]
        parts[part] = [row for row in rows if row]
        print(f'{part}: {len(parts[part])} rows, {len(rows) - len(parts[part])} too long and left out')
    if not parts['train'] or not parts['check']:
        print('Nothing to train on, or nobody held out.')
        return 1
    run = RUNS / (options.name or f'spoken-{options.model}')
    if finished_run(run) and not options.probe:
        print(f'{run.name} is finished; its result is in {run / "adapter"}. Give --name to start another one.')
        return 0
    run.mkdir(parents=True, exist_ok=True)
    model = open_model(folder, choice['embed_on_cpu'], settings)
    model.print_trainable_parameters()
    import torch
    if options.probe:
        longest = sorted(parts['train'], key=lambda row: -len(row['input_ids']))[:settings['accumulate'] * 3]
        trainer = make_trainer(model, tokenizer, longest, parts['check'][:1], run / 'probe', settings, max_steps=3)
        start = time.time()
        trainer.train()
        step = (time.time() - start) / 3
        total = math.ceil(len(parts['train']) / settings['accumulate']) * settings['epochs']
        print(f"\nIt fits. Most graphics memory used: {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB of "
              f"{torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.1f}.\nOne step takes {step:.0f} s at the longest rows, so "
              f"{total} steps take at most about {total * step / 3600:.1f} hours (plus the held-out checks).")
        return 0
    result = run_training(make_trainer(model, tokenizer, parts['train'], parts['check'], run, settings, stop_at=stop_time(options.stop_at)), run)
    (run / 'settings.json').write_text(json.dumps({**settings, 'model': choice, 'max_len': max_len}, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    print(f"The trained part is in {run / 'adapter'}. Next: merge_and_export.md." if result['finished'] else 'Saved. Run the same command to go on.')
    return 0 if result['finished'] else 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nStopped. Run the same command to go on from the last save.')
        sys.exit(2)
