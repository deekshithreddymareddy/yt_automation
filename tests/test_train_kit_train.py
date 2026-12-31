"""The training script and the merge of the training kit, on a toy model with random weights, on the processor.

Not covered here, because the packages are not installed yet: the 4-bit loading (bitsandbytes) and peft itself. Everything
around them runs for real: labels, loss, the training loop, stop, going on, early stop, and the merge arithmetic.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'train'))

import job
import merge
import train

try:
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM
except ImportError:
    torch = None


class Letters:
    """A tokenizer of one token per character; the ids stay under 128."""
    eos_token_id, pad_token_id = 1, 0

    def __call__(self, text, add_special_tokens=True):
        return {'input_ids': [2 + ord(char) % 120 for char in text]}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert not tokenize and add_generation_prompt
        return messages[-1]['content'] + '>'


def toy(seed: int = 0):
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                        num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=False))


class NoModel(unittest.TestCase):
    def test_labels_only_on_the_answer_and_a_long_row_is_left_out_whole(self):
        row = train.encode(Letters(), {'plain': 'He ran.', 'spoken': 'So he ran.'}, 100)
        self.assertEqual(row['labels'][:8], [-100] * 8)
        self.assertEqual(row['labels'][8:], row['input_ids'][8:])
        self.assertEqual(row['labels'][-1], 1, 'the model learns where to stop')
        self.assertIsNone(train.encode(Letters(), {'plain': 'He ran.', 'spoken': 'So he ran.'}, 15))

    def test_rows_need_a_licence_and_the_owner_counts_more(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'train.jsonl'
            row = {'id': 'x', 'plain': 'a', 'spoken': 'b', 'source': 's', 'licence': 'l', 'speaker': 'talk/one'}
            file.write_text(json.dumps(row) + '\n' + json.dumps({**row, 'speaker': 'owner/owner'}) + '\n', encoding='utf-8')
            self.assertEqual(len(train.load_rows(file, 3)), 4)
            file.write_text(json.dumps({**row, 'licence': ''}), encoding='utf-8')
            with self.assertRaises(ValueError):
                train.load_rows(file)

    def test_the_clock(self):
        now = dt.datetime(2026, 12, 23, 23, 0)
        self.assertEqual(train.stop_time('07:00', now), dt.datetime(2026, 12, 24, 7, 0))
        self.assertEqual(train.stop_time('23:30', now), dt.datetime(2026, 12, 23, 23, 30))
        self.assertIsNone(train.stop_time(None))

    def test_check_says_what_is_missing_and_loads_nothing(self):
        def version(name):
            raise train.importlib.metadata.PackageNotFoundError(name)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(train.importlib.metadata, 'version', version), \
                mock.patch.object(train.subprocess, 'run', return_value=mock.Mock(stdout='5000\n')):
            said = ' '.join(train.look('7b', Path(folder)))
        for part in ('peft is not installed', 'train.jsonl is missing', '5000 MB'):
            self.assertIn(part, said)

    def test_only_models_that_may_earn_money(self):
        self.assertTrue(all(model['licence'] == 'Apache-2.0' for model in job.MODELS.values()))
        self.assertNotIn('Qwen/Qwen2.5-3B-Instruct', [model['repo'] for model in job.MODELS.values()])

    def test_a_half_written_checkpoint_is_passed_over(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            for number, whole in ((20, True), (40, True), (100, False)):
                (run / f'checkpoint-{number}').mkdir()
                (run / f'checkpoint-{number}' / 'model.safetensors').write_bytes(b'x')
                if whole:
                    (run / f'checkpoint-{number}' / 'trainer_state.json').write_text('{}')
            self.assertEqual(train.last_checkpoint(run).name, 'checkpoint-40')
            self.assertFalse(train.finished_run(run))


@unittest.skipIf(torch is None, 'torch, transformers and safetensors are needed')
class Toy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name) / 'run'
        self.run.mkdir()
        self.rows = [train.encode(Letters(), {'plain': f'He ran {name}.', 'spoken': f'So he ran {name}.'}, 100)
                     for name in ('home', 'off', 'away', 'back', 'there', 'down', 'up', 'out')]
        self.settings = {**train.SETTINGS, 'accumulate': 2, 'save_every': 2, 'epochs': 3, 'learning_rate': 5e-3}

    def model(self):
        model = train.prepare(toy(), embed_on_cpu=True)
        for name, weight in model.named_parameters():       # Stands in for the LoRA part: a small piece that learns.
            weight.requires_grad = 'q_proj' in name or 'v_proj' in name
        return model

    def trainer(self, **changes):
        settings = {**self.settings, **changes.pop('settings', {})}
        return train.make_trainer(self.model(), Letters(), self.rows, self.rows[:2], self.run, settings, cpu=True, optim='adamw_torch', **changes)

    def test_the_short_loss_is_the_real_loss(self):
        model = toy().eval()
        batch = train.collate(self.rows[:3], 0)
        with torch.no_grad():
            ours, _ = train.answer_loss(model, batch)
            theirs = model(**batch).loss
        self.assertAlmostEqual(ours.item(), theirs.item(), places=5)

    def test_prepare_freezes_everything_and_keeps_the_output(self):
        before, after = toy().eval(), toy().eval()
        ids = torch.tensor([self.rows[0]['input_ids']])
        train.prepare(after, embed_on_cpu=True)
        self.assertFalse(any(weight.requires_grad for weight in after.parameters()))
        self.assertTrue(torch.allclose(before(ids).logits, after(ids).logits, atol=1e-5))

    def test_it_learns_stops_goes_on_and_ends(self):
        with mock.patch('builtins.print'):
            (self.run / 'STOP').write_text('')
            trainer = self.trainer()
            with mock.patch.object(Path, 'unlink'):                     # Leave the STOP file: asked to stop at once.
                stopped = train.run_training(trainer, self.run)
            self.assertEqual((stopped['finished'], stopped['step']), (False, 1))
            self.assertFalse(train.finished_run(self.run))
            self.assertEqual(train.last_checkpoint(self.run).name, 'checkpoint-1')

            done = train.run_training(self.trainer(), self.run)
        self.assertEqual((done['finished'], done['step'], done['planned_steps']), (True, 12, 12))
        self.assertLess(done['held_out_loss'][-1], done['held_out_loss'][0])
        self.assertTrue(train.finished_run(self.run))
        self.assertTrue(any((self.run / 'adapter').glob('*.safetensors')))

    def test_it_ends_early_when_the_held_out_people_do_not_get_better(self):
        with mock.patch('builtins.print'):
            done = train.run_training(self.trainer(settings={'learning_rate': 0.0, 'patience': 2, 'epochs': 10}), self.run)
        self.assertTrue(done['finished'])
        self.assertLess(done['step'], done['planned_steps'])
        self.assertIn('stopped getting better', done['stopped_early_because'])

    def test_the_merge_is_the_adapter_put_into_the_weights(self):
        """The adapter is written the way peft writes one: base_model.model.<weight>.lora_A.weight and lora_B."""
        base, adapter, out = (self.run / name for name in ('base', 'adapter', 'merged'))
        model = toy()
        model.save_pretrained(base, max_shard_size='20KB')              # Several files, like the real model.
        self.assertGreater(len(list(base.glob('*.safetensors'))), 1)
        adapter.mkdir()
        name = 'model.layers.1.self_attn.q_proj'
        weight = model.get_submodule(name).weight
        a, b = torch.randn(4, weight.shape[1]), torch.randn(weight.shape[0], 4)
        config = {'peft_type': 'LORA', 'r': 4, 'lora_alpha': 8, 'bias': 'none'}
        (adapter / 'adapter_config.json').write_text(json.dumps(config))
        save_file({f'base_model.model.{name}.lora_A.weight': a, f'base_model.model.{name}.lora_B.weight': b}, adapter / 'adapter_model.safetensors')
        with mock.patch('builtins.print'):
            self.assertEqual(merge.merge(base, adapter, out), 1)
        merged = Qwen2ForCausalLM.from_pretrained(out)
        self.assertTrue(torch.allclose(merged.get_submodule(name).weight, weight + 2 * (b @ a), atol=1e-5))
        other = 'model.layers.0.self_attn.q_proj'
        self.assertTrue(torch.equal(merged.get_submodule(other).weight, model.get_submodule(other).weight))

        (adapter / 'adapter_config.json').write_text(json.dumps({**config, 'use_dora': True}))
        with self.assertRaisesRegex(ValueError, 'use_dora'):
            merge.merge(base, adapter, out)
        (adapter / 'adapter_config.json').write_text(json.dumps(config))
        save_file({'base_model.model.model.layers.9.x.lora_A.weight': a, 'base_model.model.model.layers.9.x.lora_B.weight': b},
                  adapter / 'adapter_model.safetensors')
        with mock.patch('builtins.print'), self.assertRaisesRegex(ValueError, 'not in this base model'):
            merge.merge(base, adapter, out)


if __name__ == '__main__':
    unittest.main()
