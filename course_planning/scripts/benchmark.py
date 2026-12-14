"""Resumable orchestration around the unmodified course episode function."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import fcntl
from importlib.metadata import version
import json
import multiprocessing as mp
import platform
from time import monotonic

from scripts import course


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def validate(row, expected, seen):
    key = row['scene_seed'], row['sample_seed']
    if key not in expected or key in seen:
        raise ValueError(f'Duplicate or unexpected episode {key}')
    peak = row['max_placed']
    if (type(peak) is not int or not 0 <= peak <= 4
            or not 1 <= row['steps'] <= course.TASK['horizon']
            or row['agent_s'] < 0 or row['seconds'] < 0):
        raise ValueError(f'Invalid episode metrics {key}')
    return key


def read_completed(folder, manifest, expected):
    path = folder/'manifest.json'
    journal = folder/'episodes.jsonl'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f'Configuration, runtime or sources changed. Choose a new --out for {folder}')
    elif journal.exists():
        raise ValueError(f'Episode log is missing its manifest in {folder}')
    else:
        write_json(path, manifest)
    completed = {}
    if journal.exists():
        with journal.open() as source:
            for line in source:
                row = json.loads(line)
                key = validate(row, expected, completed)
                completed[key] = row
    return completed


def summarize(completed, manifest, elapsed):
    from assignment.training.planning import evaluate

    rows = list(completed.values())
    count = len(rows)
    peak = sum(r['max_placed'] for r in rows)
    report = evaluate.summarize(rows, course.TASK['target_count'])
    report.update(
        scope=manifest['scope'], planner=manifest['design']['name'],
        peak_sum=peak, mean_peak=peak / count,
        mean_final=sum(r['final_count'] for r in rows) / count,
        mean_episode_s=sum(r['seconds'] for r in rows) / count,
        mean_agent_s=sum(r['agent_s'] for r in rows) / count,
        agent_ms_per_block=1000 * sum(r['agent_s'] for r in rows) / sum((r['steps'] + 4)//5 for r in rows),
        active_wall_s=round(elapsed, 3),
        per_seed_mean_peak={str(s): sum(r['max_placed'] for r in rows if r['sample_seed'] == s)
                            / len(manifest['scenes']) for s in manifest['sample_seeds']},
    )
    rate = manifest['usd_per_hour']
    if rate is not None:
        report['estimated_usd'] = round(elapsed * rate / 3600, 4)
    return report


def dispatch(jobs, workers, gpus, design, renderer):
    from assignment.training.planning import evaluate

    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=course.init_worker,
                             initargs=(ctx.Value('i', 0), gpus, design, renderer)) as pool:
        pending = {}
        while True:
            for _ in range(workers - len(pending)):
                job = next(jobs, None)
                if job is None:
                    break
                pending[pool.submit(evaluate.run_episode, job)] = (job[4], job[-1])
            if not pending:
                return
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                scene, sample = pending.pop(future)
                result = future.result()
                if result['scene_seed'] != scene:
                    raise ValueError('Episode scene differs from request')
                yield dict(result, sample_seed=sample)


def execute(folder, manifest, inputs, design):
    scenes, seeds = manifest['scenes'], manifest['sample_seeds']
    expected = {(scene, seed) for scene in scenes for seed in seeds}
    if manifest['scope'] == 'full' and (len(expected) != 900 or tuple(seeds) != course.SEEDS):
        raise ValueError('Full evaluation requires 300 official scenes and seeds 0, 2, 3')
    completed = read_completed(folder, manifest, expected)
    prior = max((r['active_wall_s'] for r in completed.values()), default=0.)
    start = monotonic()

    def jobs():
        for scene, sample in sorted(expected - completed.keys(), key=lambda pair: pair[::-1]):
            video = str(folder/'videos'/f'{scene}-{sample}.mp4') if manifest['video'] else None
            yield (design.kind, str(inputs['policy']), str(inputs['world_model']), design.config,
                   scene, course.TASK, 128, video, str(inputs['goals']), sample)

    print(f'{folder}  {len(completed)}/{len(expected)} complete', flush=True)
    if completed.keys() != expected:
        peak = sum(r['max_placed'] for r in completed.values())
        with (folder/'episodes.jsonl').open('a', buffering=1) as journal:
            for record in dispatch(jobs(), manifest['workers'], manifest['gpus'], design, manifest['renderer']):
                pair = validate(record, expected, completed)
                record['active_wall_s'] = round(prior + monotonic() - start, 3)
                journal.write(json.dumps(record, allow_nan=False) + '\n')
                completed[pair] = record
                peak += record['max_placed']
                print(f'{len(completed)}/{len(expected)}  {pair}  peak {record["max_placed"]}  '
                      f'running mean {peak / len(completed):.4f}', flush=True)
    if completed.keys() != expected:
        raise RuntimeError('Incomplete evaluation. Resume with the same command.')
    elapsed = max(r['active_wall_s'] for r in completed.values())
    report = summarize(completed, manifest, elapsed)
    write_json(folder/'report.json', report)
    print(json.dumps(report, indent=2))


def run(args, design, folder):
    import numpy as np

    inputs, scenes = course.verify(args.course_root)
    if args.screen:
        rng = np.random.default_rng(args.draw_seed)
        scenes = sorted(rng.choice(scenes, args.screen, replace=False).tolist())
    manifest = dict(
        design=asdict(design), scope='screen' if args.screen else 'full',
        scenes=scenes, sample_seeds=args.policy_seeds, draw_seed=args.draw_seed if args.screen else None,
        task=course.TASK, resolution=128, release=course.RELEASE, course_revision=course.COURSE_REVISION,
        source_sha256=course.source_hash(), python=platform.python_version(),
        packages={name: version(name) for name in ('torch', 'numpy', 'scipy', 'mujoco', 'gymnasium')},
        renderer=args.renderer, workers=args.workers, gpus=args.gpus, video=args.video,
        usd_per_hour=args.usd_per_hour,
    )
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.official:
            from scripts.official import run_native
            if any(folder.glob('*.json')):
                raise ValueError(f'Native reports already exist in {folder}. Choose a fresh --out.')
            write_json(folder.parent/'official-run.json', manifest)
            run_native(folder, manifest, inputs, design)
        else:
            execute(folder, manifest, inputs, design)
