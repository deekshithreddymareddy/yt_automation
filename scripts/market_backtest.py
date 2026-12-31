"""Offline backtest of the market brain's score (DESIGN section 12): reported, never asserted.

    .venv\\Scripts\\python.exe scripts\\market_backtest.py PROBE_RAW_JSON [--json]

PROBE_RAW_JSON is the live probe's raw.json ({"topics": {name: {...}}}). Only topics whose safety note starts
with "ok" are scored: the CAUTION and EXCLUDE controls (child victims, living family) never reach the brain.

For each topic it rebuilds the two market parts the brain would see:
  bank  TopicBank's fear_score (topicbank.fear_score when it imports, else the same formula here) from the
        Wikipedia readers a month only. Documentation, hookability, timing and balance are held equal for every
        topic (the probe did not measure them), so the bank part ranks topics by Wikipedia demand alone.
  yt    market.score.yt_part of the gap scores. When a topic carries its per-video search results
        ("videos": [{views, published | age_days, duration_s | duration_seconds, channel_id, subs}] in relevance
        order) they go through market.scan.gap_scores itself, the code the brain decides with. The probe's
        raw.json has only summary fields, so for it the gap is REBUILT from them: that rebuild takes the long
        median over all 50 results (scan uses the top 20 and needs 2 long ones), and it cannot apply scan's
        2026-08-27 view-change pool or its Shorts/age rules. Each row says which one it used.
Then market_only = combine(bank, yt) (no own data, L = 1) and the Spearman correlation of each against the
observed long-form median views and small-channel wins. The target from the design is rho >= 0.7.

Honesty rules of the report: demand_yt is itself a function of the long median, so the yt and combined rows are
circular and are never marked as meeting the target. The bank row (Wikipedia only) is the out-of-sample check
that carries the target mark; "yt without demand" is the other honest row.

No network, no keys, no files written. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datetime import datetime, timedelta, timezone  # noqa: E402

from market import scan, score  # noqa: E402

DAYS_PER_MONTH = 30.4
NEUTRAL = {'doc': 0.7, 'hookability': 6}     # Held equal for every topic: the probe did not measure them.
TOP_N = 20
SMALL_WIN_SCALE = 5                          # room = small_wins / 5 (market.scan)
SATURATED_UPLOADS, SATURATED_HIT_SHARE = 25, 0.15
FAD_LONG, FAD_SHORTS_SHARE, FAD_SHORT_RATIO = 5_000, 0.65, 3
TARGET = 0.7


def _num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def safe(entry: dict) -> bool:
    """Only topics the probe marked ok are scored."""
    return str(entry.get('safety') or '').strip().casefold().startswith('ok')


def wiki_month(entry: dict) -> float | None:
    per_day = _num(entry.get('wiki_60d_per_day'))
    return None if per_day is None else round(per_day * DAYS_PER_MONTH)


def bank_idea(entry: dict) -> dict:
    """The fear idea TopicBank would hold for this topic, with only the Wikipedia evidence filled in."""
    median = wiki_month(entry)
    return {'genre': 'fear', 'topic': entry.get('label') or '', 'thin': median is None, **NEUTRAL,
            'evidence': {'wiki': {'median': median, 'spike': False}} if median is not None else {}}


def _local_fear_score(idea: dict) -> int:
    """topicbank.fear_score for a topic with no timing and full balance (used when topicbank cannot import)."""
    median = (idea['evidence'].get('wiki') or {}).get('median')
    if median is not None:
        demand = score.clamp((math.log10(median) - 3) / 2) if median >= 1 else 0.0
    else:
        demand = 0.6 * 5 / 10
    value = round(100 * (0.35 * demand + 0.20 * idea['doc'] + 0.15 * 0.0 + 0.15 * idea['hookability'] / 10
                         + 0.15 * 1.0))
    return int(score.clamp(value - (15 if idea.get('thin') else 0), 0, 100))


def bank_score(idea: dict) -> tuple[int, str]:
    """(0-100, which scorer): the real topicbank.fear_score when it imports cleanly."""
    try:
        import topicbank
        return int(topicbank.fear_score(idea)), 'topicbank.fear_score'
    except Exception:                                   # noqa: BLE001 - another engineer may be mid-edit.
        return _local_fear_score(idea), 'local copy of fear_score'


def _when(raw: dict) -> datetime:
    """The probe's own time (run_at), so ages are as they were then; a fixed date when it is missing."""
    try:
        moment = datetime.fromisoformat(str(raw.get('run_at')).replace('Z', '+00:00'))
    except (TypeError, ValueError):
        moment = datetime(2026, 12, 20, tzinfo=timezone.utc)
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def scan_gap(videos: list, now: datetime) -> dict | None:
    """market.scan.gap_scores on a topic's per-video results (the code the brain really uses)."""
    rows, subs = [], {}
    for n, video in enumerate(videos):
        if not isinstance(video, dict):
            continue
        published = video.get('published')
        if published is None and _num(video.get('age_days')) is not None:
            published = now - timedelta(days=float(video['age_days']))
        channel = video.get('channel_id') if isinstance(video.get('channel_id'), str) else f'UC{n:022d}'
        rows.append({'views': video.get('views'), 'published': published, 'channel_id': channel,
                     'duration_s': video.get('duration_s', video.get('duration_seconds'))})
        if channel not in subs:
            subs[channel] = video.get('subs')
    return scan.gap_scores(rows, subs, now) if rows else None


def gap_of(entry: dict, now: datetime | None = None) -> tuple[dict | None, str]:
    """(gap values, source). source 'scan': market.scan.gap_scores on per-video results; 'summary': rebuilt from
    the probe's summary fields (NOT the scan code: see the module note); '' when YouTube was not read."""
    videos = entry.get('videos')
    if isinstance(videos, list) and videos:
        gap = scan_gap(videos, now or datetime(2026, 12, 20, tzinfo=timezone.utc))
        if gap is not None:
            return gap, 'scan'
    return summary_gap(entry), 'summary'


def summary_gap(entry: dict) -> dict | None:
    """The five values rebuilt from summary fields (None when YouTube was not read). Approximate only."""
    long_median = _num(entry.get('yt_long_median_views'))
    wins = _num(entry.get('yt_small_chan_wins'))
    big = _num(entry.get('yt_top20_bigchan'))
    if long_median is None or wins is None or big is None:
        return None
    uploads = _num(entry.get('yt_last90_count')) or 0
    hits = _num(entry.get('yt_last90_10k')) or 0
    shorts_share = _num(entry.get('yt_shorts_share')) or 0
    short_median = _num(entry.get('yt_short_median_views')) or 0
    demand = score.clamp((math.log10(long_median) - 3) / 2) if long_median >= 1 else 0.0
    return {'demand_yt': round(demand, 2), 'room': round(score.clamp(wins / SMALL_WIN_SCALE), 2),
            'crowd': round(score.clamp(big / TOP_N), 2),
            'saturated': uploads >= SATURATED_UPLOADS and hits / uploads < SATURATED_HIT_SHARE,
            'fad': long_median < FAD_LONG and (shorts_share >= FAD_SHORTS_SHARE
                                               or short_median >= FAD_SHORT_RATIO * long_median)}


def backtest(raw: dict) -> dict:
    """Score every safe probe topic and correlate the parts with what YouTube showed."""
    topics = raw.get('topics') if isinstance(raw, dict) else None
    now = _when(raw if isinstance(raw, dict) else {})
    rows, scorers, skipped, sources = [], set(), [], {}
    for name, entry in (topics or {}).items():
        if not isinstance(entry, dict):
            continue
        if not safe(entry):
            skipped.append(name)
            continue
        idea = bank_idea(entry)
        idea['score'], scorer = bank_score(idea)
        scorers.add(scorer)
        gap, source = gap_of(entry, now)
        if gap is None:
            source = ''
        sources[source or 'none'] = sources.get(source or 'none', 0) + 1
        _, market_only, parts = score.score_idea(idea, gap, {}, {'kind': 'long'})
        no_demand = score.yt_part(dict(gap, demand_yt=0.0)) if gap else None
        rows.append({'topic': name, 'wiki_month': wiki_month(entry), 'bank': parts['bank'], 'yt': parts['yt'],
                     'yt_no_demand': None if no_demand is None else round(no_demand, 4),
                     'combined': market_only, 'saturated': bool(gap and gap['saturated']),
                     'fad': bool(gap and gap['fad']), 'long_median': _num(entry.get('yt_long_median_views')),
                     'small_wins': _num(entry.get('yt_small_chan_wins')), 'yt_source': source})
    rows.sort(key=lambda item: -item['combined'])

    def rho(field, target):
        return score.spearman([item[field] for item in rows], [item[target] for item in rows])

    return {'n': len(rows), 'rows': rows, 'skipped': skipped, 'bank_scorer': sorted(scorers),
            'yt_sources': sources, 'out_of_sample': ['bank_vs_long_median', 'yt_no_demand_vs_long_median',
                                                     'bank_vs_small_wins'],
            'rho': {'bank_vs_long_median': rho('bank', 'long_median'),
                    'yt_vs_long_median': rho('yt', 'long_median'),
                    'yt_no_demand_vs_long_median': rho('yt_no_demand', 'long_median'),
                    'combined_vs_long_median': rho('combined', 'long_median'),
                    'bank_vs_small_wins': rho('bank', 'small_wins'),
                    'combined_vs_small_wins': rho('combined', 'small_wins')},
            'target': TARGET}


def _cell(value, digits: int = 2) -> str:
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'yes' if value else ''
    if isinstance(value, float) and not value.is_integer():
        return f'{value:.{digits}f}'
    return f'{int(value):,}'


def render(report: dict) -> str:
    """A plain-text report: one line per topic, then the Spearman correlations."""
    head = (f"{'topic':<26}{'wiki/mo':>9}{'bank':>7}{'yt':>7}{'comb':>7}  {'sat':<4}{'fad':<4}{'long med':>10}"
            f"{'wins':>6}  yt from")
    lines = [f"Market score backtest on {report['n']} safe probe topics "
             f"(bank part: {', '.join(report['bank_scorer']) or '-'})", '', head, '-' * len(head)]
    for item in report['rows']:
        lines.append(f"{item['topic'][:25]:<26}{_cell(item['wiki_month']):>9}{_cell(item['bank']):>7}"
                     f"{_cell(item['yt']):>7}{_cell(item['combined']):>7}  {_cell(item['saturated']):<4}"
                     f"{_cell(item['fad']):<4}{_cell(item['long_median']):>10}{_cell(item['small_wins']):>6}"
                     f"  {item.get('yt_source') or '-'}")
    if report['skipped']:
        lines += ['', f"Not scored (probe safety note is not ok): {', '.join(report['skipped'])}"]
    sources = report.get('yt_sources') or {}
    lines += ['', 'yt part from: ' + (', '.join(f'{name} {count}' for name, count in sorted(sources.items())) or '-')]
    if sources.get('summary'):
        lines += ['  summary = rebuilt from the probe\'s summary fields, NOT market.scan.gap_scores (long median of',
                  '  all 50 results, no top-20 rule, no view-change pool): it does not test the scan code.',
                  '  Save per-video results ("videos") in the probe to run the real scan.']
    lines += ['', 'Spearman rho (n = %d):' % report['n']]
    honest = set(report.get('out_of_sample') or [])
    for name, value in report['rho'].items():
        mark = ''
        if value is not None and name in honest and name.endswith('long_median'):
            mark = '  meets target' if value >= report['target'] else f"  below target {report['target']}"
        elif value is not None and name not in honest:
            mark = '  (circular: demand_yt comes from the long median)' if 'long_median' in name else ''
        lines.append(f"  {name:<30}{'n/a' if value is None else f'{value:+.2f}'}{mark}")
    lines += ['', 'Only out-of-sample rows carry a target mark: demand_yt is computed from the long median itself,',
              'so the yt and combined rows are circular. Small sample: exploratory, not proof.']
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Offline backtest of market.score on the probe data.')
    parser.add_argument('probe', type=Path, help="the probe's raw.json")
    parser.add_argument('--json', action='store_true', help='print the report as JSON')
    args = parser.parse_args(argv)
    try:
        raw = json.loads(args.probe.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        print(f'Cannot read the probe file: {error}', file=sys.stderr)
        return 2
    report = backtest(raw)
    print(json.dumps(report, indent=1) if args.json else render(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
