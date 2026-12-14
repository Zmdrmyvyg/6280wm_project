"""Run the pinned course CLI with the selected planner installed in each worker."""
from functools import partial
import json
import sys

from scripts import course


def run_native(folder, manifest, inputs, design):
    from assignment.training.planning import evaluate

    selector = {}
    if design.kind == 'goal':
        selector = dict(planner=design.name, num_candidate=design.max_candidates)
        if design.historical:
            selector.update(historical=True, num_candidate=design.config['candidates'])
    cli = [
        'evaluate.py', str(inputs['policy']), '--world-model', str(inputs['world_model']),
        '--goals', str(inputs['goals']), '--kind', design.kind, '--configs', json.dumps(selector),
        '--split', 'val', '--start-seed', '100000', '--scenes', '300',
        '--target-count', '4', '--horizon', '1795', '--resolution', '128',
        '--sample-seeds', *map(str, course.SEEDS), '--workers', str(manifest['workers']),
        '--gpus', ','.join(map(str, manifest['gpus'])), '--out-dir', str(folder),
    ]
    # The course uses spawn. The child imports an unmodified evaluate module
    # and calls its normal GPU initializer before binding the selected class.
    argv, initializer = sys.argv, evaluate.init_worker
    try:
        sys.argv = cli
        evaluate.init_worker = partial(course.init_worker, design=design,
                                       renderer=manifest['renderer'], selector=selector)
        evaluate.main()
    finally:
        sys.argv, evaluate.init_worker = argv, initializer

    # Read back the untouched reports and require the full official matrix.
    expected = set(manifest['scenes'])
    seeds = set()
    for path in folder.glob('*.json'):
        report = json.loads(path.read_text())
        seed, rows = report['sample_seed'], report['episodes']
        if (seed in seeds or len(rows) != 300 or {r['scene_seed'] for r in rows} != expected
                or report['config'] != selector or report['task'] != course.TASK
                or report['summary']['episodes'] != 300):
            raise ValueError(f'Unexpected course report {path}')
        seeds.add(seed)
    if seeds != set(course.SEEDS):
        raise ValueError('Missing native reports for the three official seeds')
