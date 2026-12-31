"""Optional real local-model smoke test: python tests/smoke_seo.py."""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_runtime import ROOT
from seo.generation import titles
from seo.models import Brief
from seo.providers import LocalProvider


if __name__ == '__main__':
    brief = Brief(topic='Python video editing', primary_keyword='Python video editing',
                  script='Learn Python video editing using FFmpeg. Trim a video, add captions and export '
                         'a vertical clip locally. Check caption timing before publishing. This guide uses Python '
                         'and FFmpeg to automate basic editing tasks for beginner creators.', provider='ollama', count=10)
    started = time.perf_counter()
    result = titles(brief, LocalProvider(ROOT / 'outputs'))
    result['seconds'] = round(time.perf_counter()-started, 3)
    target = ROOT / 'outputs/seo-verification/live-provider.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    count = sum(row['source'] == 'ollama' for row in result['titles'])
    print(f"{len(result['titles'])} validated titles; {count} from Ollama; {result['seconds']}s")
    print(f'Report: {target}')
    if count == 0:
        raise SystemExit('Local model produced no validated titles; rule-based fallback worked. See report warnings.')
