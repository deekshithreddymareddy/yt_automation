"""Did the training help? You pick the better of two versions without knowing which is which; then it counts.

    python tools/train/blind_test.py make --trained yt-story          # asks both models, writes a page you open in the browser
    python tools/train/blind_test.py count answers.json               # who won

Two questions are mixed on the page: trained against untrained, and trained against NO rewrite at all. The second one decides:
if you like Claude's own text as much, the model is not worth switching on. Every answer first has to pass guard.py, exactly
as in the app; an answer that changed a fact never reaches the page, and the report says how often that happened.

Use new scenes, not ones used in training: a folder or file of scenes (--scenes), or the held-out speakers (the default).
The page is one local file. It loads nothing from the internet and sends nothing. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import sys
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard

APP = HERE.parents[1]
OUT = APP / '.tools' / 'train-blind'
TEST = APP / '.tools' / 'train-data' / 'dataset' / 'test.jsonl'
OLLAMA = 'http://127.0.0.1:11434/api/chat'


def scenes(path: Path) -> list[str]:
    """One scene per .txt, per paragraph of one .txt, or the plain side of a dataset file."""
    if path.is_dir():
        found = [file.read_text(encoding='utf-8') for file in sorted(path.glob('*.txt'))]
    elif path.suffix == '.jsonl':
        found = [json.loads(line)['plain'] for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    else:
        found = re.split(r'\n\s*\n', path.read_text(encoding='utf-8'))
    return [text.strip() for text in found if len(text.split()) >= 20]


def ollama(model: str):
    """ask(messages, attempt) for a local model. Another attempt uses another seed, so it can come out differently."""
    def ask(messages: list[dict], attempt: int) -> str:
        body = {'model': model, 'messages': messages, 'stream': False, 'keep_alive': '5m',
                'options': {'temperature': 0.6, 'seed': 11 + attempt, 'num_ctx': 4096}}
        with urlopen(Request(OLLAMA, json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=300) as answer:
            return json.loads(answer.read())['message']['content']
    return ask


def make_pairs(texts: list[str], trained, untrained, rng: random.Random) -> tuple[list[dict], dict]:
    """[{id, against, a, b, trained_is}] in random order and on random sides, and how often each model was refused."""
    pairs, refused, reasons = [], {'trained': 0, 'untrained': 0}, []
    results = {name: [guard.rewrite(text, ask) for text in texts] for name, ask in (('trained', trained), ('untrained', untrained))}
    for index, text in enumerate(texts):
        ours, theirs = results['trained'][index], results['untrained'][index]
        for name, result in (('trained', ours), ('untrained', theirs)):
            refused[name] += not result['used']
            reasons += [f'{name}, scene {index + 1}: {problem}' for problem in result['problems'][:2]]
        if not ours['used']:
            continue
        rivals = [('no rewrite', text)] + ([('untrained', theirs['text'])] if theirs['used'] else [])
        for against, other in rivals:
            if ' '.join(other.split()) == ' '.join(ours['text'].split()):
                continue                                       # Nothing to choose between.
            side = rng.choice('ab')
            pairs.append({'against': against, 'trained_is': side, 'a': ours['text'] if side == 'a' else other,
                          'b': other if side == 'a' else ours['text']})
    rng.shuffle(pairs)
    for number, pair in enumerate(pairs, 1):
        pair['id'] = number
    return pairs, {'scenes': len(texts), 'refused': refused, 'reasons': reasons}


PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Which one sounds better?</title><style>
body{font:18px/1.6 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px;background:#faf9f6;color:#222}
h1{font-size:26px;margin:0 0 4px}.two{display:grid;grid-template-columns:1fr 1fr;gap:20px}.card{background:#fff;border:1px solid #ccc;
border-radius:10px;padding:18px;white-space:pre-wrap}.card b{display:block;font-size:22px}
button{font:inherit;padding:12px 20px;margin:18px 8px 0 0;border-radius:8px;border:1px solid #555;background:#fff;cursor:pointer}
button:hover,button:focus{background:#222;color:#fff}@media(max-width:700px){.two{grid-template-columns:1fr}}
@media(prefers-color-scheme:dark){body{background:#181818;color:#eee}.card,button{background:#242424;color:#eee;border-color:#555}}
</style><h1>Which one sounds more like a person telling you a story?</h1>
<p>Read both out loud. Pick the one you would keep listening to. <span id="at"></span></p>
<div class="two"><div class="card"><b>A</b><span id="a"></span></div><div class="card"><b>B</b><span id="b"></span></div></div>
<p id="buttons"><button data-pick="a">A is better</button><button data-pick="b">B is better</button>
<button data-pick="same">No difference</button><button id="back">Back</button></p>
<script id="pairs" type="application/json">__PAIRS__</script><script>
const pairs=JSON.parse(document.getElementById('pairs').textContent),key='blind-'+__TEST__,$=id=>document.getElementById(id);
let picks={};try{picks=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
let now=pairs.findIndex(p=>!(p.id in picks));if(now<0)now=pairs.length;
function save(){const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify({test:__TEST__,picks})],
{type:'application/json'}));link.download='answers.json';link.click()}
function show(){if(now>=pairs.length){$('at').textContent='All done. Thank you.';document.querySelector('.two').hidden=true;
document.querySelector('.two').style.display='none';$('buttons').innerHTML='<button id="save">Save my answers</button>';$('save').onclick=save;return}
$('at').textContent='Pair '+(now+1)+' of '+pairs.length+'.';$('a').textContent=pairs[now].a;$('b').textContent=pairs[now].b;scrollTo(0,0)}
document.querySelectorAll('[data-pick]').forEach(b=>b.onclick=()=>{picks[pairs[now].id]=b.dataset.pick;
try{localStorage.setItem(key,JSON.stringify(picks))}catch(e){}now++;show()});
$('back').onclick=()=>{if(now>0){now--;show()}};show();
</script></html>'''


def page(pairs: list[dict], test: str) -> str:
    """Only the two texts go into the page. Which one is which stays in key.json, so even the page's source gives nothing away."""
    shown = json.dumps([{'id': pair['id'], 'a': pair['a'], 'b': pair['b']} for pair in pairs], ensure_ascii=False)
    # "</script>" inside a text must not end the block.
    return PAGE.replace('__TEST__', json.dumps(test)).replace('__PAIRS__', shown.replace('<', '\\u003c'))


def chance(wins: int, losses: int) -> float:
    """How likely this many wins or more would be if both were equally good."""
    total = wins + losses
    return sum(math.comb(total, k) for k in range(wins, total + 1)) / 2 ** total if total else 1.0


def count(key: dict, answers: dict) -> dict:
    if answers.get('test') != key['test']:
        raise ValueError('these answers belong to another test')
    table = {}
    for pair in key['pairs']:
        pick = answers['picks'].get(str(pair['id']))
        row = table.setdefault(pair['against'], {'trained_won': 0, 'trained_lost': 0, 'no_difference': 0, 'not_answered': 0})
        row['not_answered' if pick is None else 'no_difference' if pick == 'same' else 'trained_won' if pick == pair['trained_is'] else 'trained_lost'] += 1
    for row in table.values():
        row['chance_if_equal'] = round(chance(row['trained_won'], row['trained_lost']), 3)
    return table


def verdict(table: dict) -> str:
    row = table.get('no rewrite')
    if not row or row['trained_won'] + row['trained_lost'] < 12:
        return 'Too few picks to say anything. At least 12 clear picks against "no rewrite" are needed; 20 or more is better.'
    if row['trained_won'] > row['trained_lost'] and row['chance_if_equal'] <= 0.1:
        return 'The trained model beat the text without a rewrite. It is worth switching on.'
    return 'The trained model did not clearly beat the text without a rewrite. Leave it off.'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=OUT)
    commands = parser.add_subparsers(dest='command', required=True)
    maker = commands.add_parser('make')
    maker.add_argument('--scenes', type=Path, default=TEST)
    maker.add_argument('--trained', default='yt-story')
    maker.add_argument('--untrained', default='qwen2.5:7b')
    maker.add_argument('--most', type=int, default=20, help='scenes to use')
    counter = commands.add_parser('count')
    counter.add_argument('answers', type=Path)
    options = parser.parse_args(argv)
    if options.command == 'make':
        rng = random.Random()
        texts = scenes(options.scenes)
        rng.shuffle(texts)
        pairs, report = make_pairs(texts[:options.most], ollama(options.trained), ollama(options.untrained), rng)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if not pairs:
            print('No pairs: every answer was refused, or the models did not answer. Is Ollama running?')
            return 1
        test = f'{rng.getrandbits(48):012x}'
        options.out.mkdir(parents=True, exist_ok=True)
        (options.out / 'key.json').write_text(json.dumps({'test': test, 'report': report, 'pairs': [
            {'id': pair['id'], 'against': pair['against'], 'trained_is': pair['trained_is']} for pair in pairs]}, indent=2), encoding='utf-8')
        (options.out / 'blind_test.html').write_text(page(pairs, test), encoding='utf-8')
        print(f"{len(pairs)} pairs. Open {options.out / 'blind_test.html'} (do not open key.json), then: blind_test.py count answers.json")
        return 0
    key = json.loads((options.out / 'key.json').read_text(encoding='utf-8'))
    table = count(key, json.loads(options.answers.read_text(encoding='utf-8')))
    print(json.dumps(table, indent=2))
    scenes_, refused = key['report']['scenes'], key['report']['refused']
    print(f"The fact guard refused {refused['trained']} of {scenes_} trained and {refused['untrained']} of {scenes_} untrained answers.")
    print(verdict(table))
    return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main())
