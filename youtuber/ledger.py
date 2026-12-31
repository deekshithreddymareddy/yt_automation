"""The open-loop ledger: which questions a chapter closes, opens, leaves open or must never ask again, and a free check
of the finished chapters against it. Loops are the plan's own open_loops (question, opened_in, paid_in; 1-based)."""
from __future__ import annotations

import re

STOP = set('a an and are as at be been but by did do does for from had has have he her him his how i if in into is it its '
           'not of on or our out she so than that the their them then there they this to up was we were what when where '
           'which who whose why will with would you your'.split())


def loops_of(plan: dict | None) -> list[dict]:
    out = []
    for loop in (plan or {}).get('open_loops') or (plan or {}).get('loops') or []:
        if isinstance(loop, dict) and str(loop.get('question') or '').strip():
            out.append({'question': str(loop['question']).strip(), 'opened_in': loop.get('opened_in'),
                        'paid_in': loop.get('paid_in')})
    return out


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", re.sub(r"['’]\w*", '', text.lower()))
    return {re.sub(r'(?:ing|ed|es|s)$', '', w) if len(w) > 4 else w for w in words if w not in STOP and len(w) > 2}


def line(plan: dict, number: int) -> str:
    loops = loops_of(plan)
    if not loops:
        return ''
    num = lambda value: value if isinstance(value, int) else 99
    groups = (('close', [x for x in loops if num(x['paid_in']) == number]),
              ('open', [x for x in loops if num(x['opened_in']) == number]),
              ('still open, keep it alive', [x for x in loops if num(x['opened_in']) < number < num(x['paid_in'])]),
              ('already closed, never ask again', [x for x in loops if num(x['paid_in']) < number]))
    parts = [f'{name}: ' + '; '.join(x['question'] for x in rows) for name, rows in groups if rows]
    return 'LOOP LEDGER for this chapter. ' + '. '.join(p.rstrip('.?!') for p in parts) + '.' if parts else ''


def verify(chapters, plan: dict | None = None) -> list[dict]:
    """[{chapter, code, question, hint}]: a loop its chapter never touches (LOOP_UNPAID) or asks again after it was
    closed (LOOP_REASKED). Word overlap only, so these are notes for a rewrite, never a hard fail."""
    from .naturalness import _chapter_text, sentences
    texts = [_chapter_text(c) for c in chapters or []]
    if len(texts) < 2:
        return []
    issues = []
    for loop in loops_of(plan):
        terms, paid = _terms(loop['question']), loop['paid_in']
        if len(terms) < 2 or not isinstance(paid, int) or not 1 <= paid <= len(texts):
            continue
        if len(terms & _terms(texts[paid - 1])) / len(terms) < 0.34:
            issues.append({'chapter': paid - 1, 'code': 'LOOP_UNPAID', 'question': loop['question'],
                           'hint': f'this chapter must answer: {loop["question"]}'})
        for number in range(paid + 1, len(texts) + 1):
            for s in sentences(texts[number - 1]):
                if s.text.rstrip().endswith('?') and len(terms & _terms(s.text)) / len(terms) >= 0.75:
                    issues.append({'chapter': number - 1, 'code': 'LOOP_REASKED', 'question': loop['question'],
                                   'hint': f'already answered in chapter {paid}: do not ask it again ("{s.text[:80]}")'})
                    break
    return issues
