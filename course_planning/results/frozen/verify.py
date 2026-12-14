"""Check the archived results using Python's standard library. No simulator is started."""

import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL = {
    'midpoint': 2054, 'clean_prefix': 1985, 'timed': 1981,
    'antithetic_feedback': 1919, 'antithetic': 1903,
}
EXCLUDED = {'grasp_memory': 3235}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validation_scenes():
    # The course split uses SHA-256 buckets 80 through 89 for validation.
    for seed in itertools.count(100000):
        digest = hashlib.sha256(f'stacking-split-v1/{seed}'.encode()).hexdigest()
        if 80 <= int(digest, 16) % 100 < 90:
            yield seed


def pair(row):
    return row['scene_seed'], row['sample_seed']


def load_episodes():
    groups = defaultdict(list)
    with (ROOT / 'episodes.csv').open() as handle:
        for row in csv.DictReader(handle):
            run = row.pop('run')
            episode = {field: json.loads(value) if value else None for field, value in row.items()}
            require(episode['success'] in (0, 1), f'{run} invalid success flag')
            episode['success'] = bool(episode['success'])
            groups[run].append(episode)
    return groups


def check_metrics(run, rows, timed):
    key = run['run']
    n = len(rows)
    peaks = [r['max_placed'] for r in rows]
    require(all(0 <= r['final_count'] <= r['max_placed'] <= 4 and
                len(r['stage_steps']) == r['max_placed'] and 1 <= r['steps'] <= 1795
                for r in rows), f'{key} inconsistent episode')
    agent_s = sum(r['agent_s'] for r in rows)
    blocks = sum((r['steps'] + 4) // 5 for r in rows)
    expected = dict(episodes=n, peak_sum=sum(peaks), mean_peak=sum(peaks) / n,
                    mean_final=sum(r['final_count'] for r in rows) / n,
                    four_box_peaks=peaks.count(4), successes=sum(r['success'] for r in rows),
                    mean_agent_s=agent_s / n, agent_ms_per_block=1000 * agent_s / blocks,
                    mean_episode_s=sum(r['seconds'] for r in rows) / n)
    if run['group'] == 'frozen':
        control = [timed[pair(r)] for r in rows]
        delta = [p - c for p, c in zip(peaks, control)]
        expected.update(paired_timed_mean=sum(control) / n, wins=sum(d > 0 for d in delta),
                        ties=delta.count(0), losses=sum(d < 0 for d in delta))
    for field, value in expected.items():
        require(math.isclose(float(run[field]), value, abs_tol=0.00000051),
                f'{key} incorrect {field}')


def main():
    manifests = json.loads((ROOT / 'manifests.json').read_text())
    audits = json.loads((ROOT / 'full_audits.json').read_text())
    with (ROOT / 'runs.csv').open() as handle:
        runs = list(csv.DictReader(handle))
    episodes = load_episodes()
    require(len(runs) == len(episodes) == 110 and
            {r['run'] for r in runs} == set(episodes) == set(manifests['runs']),
            'Missing or duplicate runs')
    require(sum(map(len, episodes.values())) == 7450, 'Episode count changed')
    scenes = list(itertools.islice(validation_scenes(), 300))
    require(manifests['panels']['all'] == scenes, 'Wrong released scene list')
    official = set(itertools.product(scenes, (0, 2, 3)))
    timed = {pair(r): r['max_placed'] for r in episodes['full-policy-only']}
    confirmed = {}
    for run in runs:
        key = run['run']
        rows = sorted(episodes[key], key=pair)
        data = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
        require(hashlib.sha256(data).hexdigest() == manifests['runs'][key]['episodes_sha256'],
                f'{key} changed episode data')
        panel = manifests['panels'][run['panel']]
        seeds = list(map(int, run['sample_seeds'].split()))
        pairs = set(map(pair, rows))
        require(len(pairs) == len(rows) and
                pairs == set(itertools.product(panel, seeds)) <= official,
                f'{key} missing, duplicate or unexpected pair')
        require((pairs == official) == (run['stage'] == 'full') == (key in audits),
                f'{key} incorrect full-run label')
        cfg = json.loads(run['config'])
        require(int(run['candidates']) == cfg.get('candidates', 16) <= 32,
                f'{key} inconsistent candidate count')
        require((run['group'] == 'stereo_excluded') == (run['planner'] == 'grasp_memory'),
                f'{key} inconsistent stereo label')
        check_metrics(run, rows, timed)
        if key in audits:
            a = audits[key]
            require(a['episodes'] == 900 and a['peak_sum'] == int(run['peak_sum']) and
                    a['peak_histogram'] == Counter(str(r['max_placed']) for r in rows) and
                    a['frozen_hashes_verified'] and a['recorded_source_verified'] and
                    round(a['current_boot_estimated_usd'], 6) == float(run['est_boot_usd']),
                    f'{key} disagrees with the original audit')
            confirmed[run['planner']] = a['peak_sum']
    require(confirmed == {**FULL, **EXCLUDED} and len(audits) == 6, 'Full results changed')
    print('Verified 110 runs and 7,450 episodes. Each full run has 900 distinct official pairs.')
    for planner, total in FULL.items():
        print(f'  {planner:<22} {total} / 900 = {total / 900:.4f}')
    print('Stereo grasp memory is excluded from the frozen-policy ranking.')


if __name__ == '__main__':
    main()
