"""Audit the exported continuation scores, coverage, imports and compute ratios."""

import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL_SUMS = {
    'campaign-03/full/continuation-full': 1387,
    'campaign-03/full/continuation-32': 1567,
    'campaign-06/full/continuation128': 1800,
}


def check(condition, context):
    if not condition:
        raise ValueError(f'Archive check failed for {context}')


def validation_pairs():
    """Reproduce the course's fixed validation split independently of the CSVs."""
    def selected(seed):
        tag = f'stacking-split-v1/{seed}'.encode()
        bucket = int(hashlib.sha256(tag).hexdigest(), 16) % 100
        return 80 <= bucket < 90

    scenes = itertools.islice(filter(selected, itertools.count(100000)), 300)
    return set(itertools.product(scenes, (0, 2, 3)))


def ms_per_block(records):
    seconds = sum(float(r['agent_s']) for r in records)
    blocks = sum((int(r['steps']) + 4) // 5 for r in records)
    return 1000 * seconds / blocks


def main():
    splits = json.loads((HERE / 'protocol.json').read_text())['splits']
    with (HERE / 'runs.csv').open(newline='') as source:
        runs = list(csv.DictReader(source))
    index = {r['run']: r for r in runs}
    check(len(index) == len(runs) == 60, 'run count')
    trials = defaultdict(dict)
    with (HERE / 'episodes.csv').open(newline='') as source:
        for r in csv.DictReader(source):
            run = r['run']
            pair = (int(r['scene_seed']), int(r['sample_seed']))
            check(run in index and pair not in trials[run], (run, pair))
            check(0 <= int(r['final_count']) <= int(r['max_placed']) <= 4, (run, pair))
            check(1 <= int(r['steps']) <= 1795, (run, pair))
            trials[run][pair] = r
    check(trials.keys() == index.keys(), 'coverage')
    official = validation_pairs()
    complete = {}
    for run, info in index.items():
        campaign, phase, name = run.split('/')
        split = splits['full' if phase == 'full' else f'{campaign}/{phase}']
        expected = set(itertools.product(split['scene_seeds'], split['sample_seeds']))
        trial = trials[run]
        n = len(trial)
        check(n == int(info['completed']) and len(expected) == int(info['requested']), run)
        check(trial.keys() <= expected, run)
        is_full = trial.keys() == official
        scope = 'complete900' if is_full else 'complete_subset' if n == len(expected) else 'incomplete'
        check(info['scope'] == scope, run)
        if phase == 'full':
            check(expected == official, run)
        peak_sum = sum(int(r['max_placed']) for r in trial.values())
        check(int(info['peak_sum']) == peak_sum, run)
        check(math.isclose(float(info['mean_peak']), peak_sum / n, abs_tol=5e-9), run)
        check(math.isclose(float(info['agent_ms_per_block']), ms_per_block(trial.values()), abs_tol=5e-7), run)
        if is_full:
            complete[run] = peak_sum
        imports = [r for r in trial.values() if r['reused_from']]
        check(len(imports) == int(info['imported']), run)
        for r in imports:
            old = r['reused_from']
            check(index[old]['config'] == info['config'], old)
            key = (int(r['scene_seed']), int(r['sample_seed']))
            check(dict(r, run=old, reused_from='') == trials[old][key], (run, old, key))
        if info['compute_pairs']:
            ref = 'baseline' if campaign == 'campaign-03' else 'baseline16'
            phases = ('screen', 'validation') if phase == 'full' else (phase,)
            control = {}
            for stage in phases:
                subset = trials[f'{campaign}/{stage}/{ref}']
                check(not control.keys() & subset.keys(), run)
                control.update(subset)
            check(len(control) == int(info['compute_pairs']), run)
            matched = ms_per_block([trial[k] for k in control])
            baseline = ms_per_block(control.values())
            check(math.isclose(matched, float(info['paired_agent_ms_per_block']), abs_tol=5e-7), run)
            check(math.isclose(baseline, float(info['baseline_ms_per_block']), abs_tol=5e-7), run)
            check(math.isclose(matched / baseline, float(info['compute_ratio']), abs_tol=5e-9), run)
    check(complete == FULL_SUMS, 'full results')
    print(f'Checked {len(index)} runs and {sum(map(len, trials.values()))} episode records.')
    for run, total in FULL_SUMS.items():
        print(f'{run}  {total} / 900 = {total / 900:.6f}')


if __name__ == '__main__':
    main()
