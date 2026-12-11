"""Summarize one evaluate_pipeline run and compare it with others on the episodes they share
(also for unfinished runs). The interval resamples scenes. From data/eval_pipeline:
  ../venv/bin/python - RUN OTHER... < compare_runs.py"""
import json
from pathlib import Path
import sys

import numpy as np


def load(run):
    rows = (json.loads(f.read_text()) for f in Path(run).glob('seed*/scene*.json'))
    return {(r['scene_seed'], r['policy_seed']): r for r in rows}


run, *others = sys.argv[1:]
first = load(run)
rows = list(first.values())
peak = np.array([r['max_placed'] for r in rows])
print(run)
print('  n={}  mean={:.3f}  {}  success={:.1f}%  final={:.3f}  {}'.format(
    len(rows), peak.mean(), '  '.join('>={}: {:.1f}%'.format(k, 100*(peak >= k).mean()) for k in (1, 2, 3, 4)),
    100*np.mean([bool(r['success']) for r in rows]), np.mean([r['final_count'] for r in rows]),
    '  '.join('seed{}={:.3f}'.format(s, np.mean([r['max_placed'] for r in rows if r['policy_seed'] == s] or [np.nan]))
              for s in (0, 2, 3))))
rng = np.random.default_rng(0)
for name in others:
    other = load(name)
    keys = sorted(set(first) & set(other))
    a = np.array([first[k]['max_placed'] for k in keys])
    b = np.array([other[k]['max_placed'] for k in keys])
    scene = np.unique([k[0] for k in keys], return_inverse=True)[1]
    total, count = np.bincount(scene, a-b), np.bincount(scene)
    pick = rng.integers(0, len(count), (10000, len(count)))
    boot = total[pick].sum(1)/count[pick].sum(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    print('vs {}\n  shared={}  first={:.3f}  other={:.3f}  diff={:+.3f} (95% CI {:+.3f}..{:+.3f}, P(>0)={:.1f}%)  '
          'better/same/worse={}/{}/{}'.format(name, len(keys), a.mean(), b.mean(), (a-b).mean(), low, high,
                                             100*(boot > 0).mean(), (a > b).sum(), (a == b).sum(), (a < b).sum()))
