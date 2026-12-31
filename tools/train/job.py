"""The one job our small model gets: say a finished, fact-checked scene again the way a person says it out loud.

It never researches and never writes facts. The words below are the whole instruction; training, the blind test and
the app must all send exactly these, because a small tuned model only behaves on the prompt it was trained with.
"""
from __future__ import annotations

SYSTEM = ("You turn a finished scene into the words one calm person would say to a friend. Keep every fact: each name, number, "
          "date, quote and \"not\" stays as it is, in the same order. Add nothing. Leave nothing out. Use plain words and "
          "contractions, and let some sentences run on. Answer with the spoken words only.")

# The two models that may be trained here. Both licences allow commercial use; Qwen2.5-3B is NOT one of them (research only).
MODELS = {
    '7b': {'repo': 'Qwen/Qwen2.5-7B-Instruct', 'revision': 'a09a35458c702b33eeacc393d103063234e8bc28',
           'licence': 'Apache-2.0', 'download_gb': 15.24, 'max_len': 896, 'embed_on_cpu': True},
    'small': {'repo': 'Qwen/Qwen3-4B-Instruct-2507', 'revision': 'cdbee75f17c01a7cc42f958dc650907174af0554',
              'licence': 'Apache-2.0', 'download_gb': 8.06, 'max_len': 1536, 'embed_on_cpu': False},
}


def messages(plain: str) -> list[dict]:
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': plain.strip()}]
