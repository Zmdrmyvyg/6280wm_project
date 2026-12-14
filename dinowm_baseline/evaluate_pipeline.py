r"""Evaluate goal-conditioned policies with the course episode loop.

Select a transfer planner to rank sampled trajectories with the Fourier model.
For CEM, pass --world-model to substitute the DINO-WM checkpoint. The base_policy
and base_cem variants require a plain flow-matching policy via --policy.

The default workload is 300 scenes and three policy seeds. Existing per-episode
JSONs are skipped. Use a new --out for different weights or runtime settings.
Split the work with --shards N and a distinct --shard-index for each worker.

  PYTHONPATH=third_party/course python -m dinowm_baseline.evaluate_pipeline \
      --planner midpoint --num_candidate 32 --noise 0.3 --pipeline . \
      --goals checkpoints/goals.npz --out runs/transfer
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time


def time_parts(model):
    """Make model.step add the time it spends in the encoder and in policy sampling to the
    returned dict, waiting for the GPU at both ends so that each part is charged its own work."""
    import torch
    clock, stepping = dict(encode_s=0., policy_s=0.), [False]

    def timed(owner, name, key):
        inner = getattr(owner, name)

        def call(*args, **kwargs):
            if not stepping[0]:  # the goal images are encoded on reset, outside agent_s
                return inner(*args, **kwargs)
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = inner(*args, **kwargs)
            torch.cuda.synchronize()
            clock[key] += time.perf_counter()-start
            return out
        setattr(owner, name, call)

    def step(frame, inner=model.step):
        stepping[0] = True
        try:
            return inner(frame)
        finally:
            stepping[0] = False

    timed(model.encoder, 'encode', 'encode_s')
    if hasattr(model, '_sample'):
        timed(model, '_sample', 'policy_s')
    else:
        timed(model.policy, 'sample', 'policy_s')
    model.step = step
    return clock


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--planner', required=True,
                   help='midpoint, timed, clean_prefix, antithetic, antithetic_feedback, policy_only, '
                        'rank, cem, sqp, sqp_tvlqr, base_policy or base_cem. rank selects the best of '
                        '16 policy samples, rank64 of 64, rank64+1 of 64 and the previous winner')
    p.add_argument('--num_candidate', '--num-candidate', type=int,
                   help='Transfer planner budget (default 32, max 32). Antithetic requires pairs, '
                        'CleanPrefix requires a multiple of 8.')
    p.add_argument('--world-model', type=Path, help='best.pt from dinowm_baseline.train_cls (cem, base_cem); '
                                                    'without it the Fourier checkpoints/wm.pt is used')
    p.add_argument('--policy', type=Path, help='policy.pt from policy.train_base (base_policy, base_cem); '
                                               'for other planners a custom goal policy')
    p.add_argument('--pipeline', type=Path, required=True, help='Checkout of 6280wm_project')
    p.add_argument('--goals', type=Path, required=True, help='The benchmark goals.npz')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--limit', type=int, help='Only the first N of the 900 episodes (for a quick check)')
    p.add_argument('--draw-seed', type=int, help='Shuffle scenes and rotate policy seeds for paired screens')
    p.add_argument('--cache-antithetic', action='store_true',
                   help='Cache frozen policy modulation and replay Antithetic with CUDA graphs')
    p.add_argument('--noise', type=float, default=1., help='Goal policy (all planners but base_*): standard '
                                                         'deviation of the noise its samples start from (default 1)')
    p.add_argument('--execute', type=int, default=1, help='policy_only: blocks of each sample run (default 1)')
    p.add_argument('--timing', action='store_true',
                   help="Also record encode_s and policy_s, the parts of each episode's agent_s spent in "
                        'the encoder and in policy sampling; the rest is the planner. Run alone on the GPU')
    args = p.parse_args(argv)
    if not 0 <= args.shard_index < args.shards:
        p.error('use --shards N and an index from 0 to N-1')

    # Keep the simulator from PYTHONPATH ahead of the pipeline checkout.
    sys.path.append(str(args.pipeline.resolve()))
    import numpy as np
    import torch
    from assignment.training.planning import evaluate as official
    from common.config import load_config
    from dinowm_baseline.pipeline_agent import BasePolicyAgent, PlannerAgent, PolicyAgent
    from dinowm_baseline.transfer_config import VARIANTS, validate_budget
    from dinowm_baseline.transfer_planner import TransferPlanner

    cfg, kind = load_config('evaluation'), args.planner
    if args.cache_antithetic and kind != 'antithetic':
        p.error('--cache-antithetic requires --planner antithetic')
    rank = re.fullmatch(r'rank(\d+)?(\+1)?', kind)
    if kind in VARIANTS:
        if args.world_model:
            p.error('The transfer planners use the Fourier model in checkpoints/wm.pt')
        candidates = 32 if args.num_candidate is None else args.num_candidate
        try:
            validate_budget(kind, candidates)
        except ValueError as error:
            p.error(str(error))
    elif args.num_candidate is not None:
        p.error('--num_candidate is only for ' + ', '.join(VARIANTS))
    if not rank and kind not in VARIANTS and kind not in ('policy_only', 'cem', 'sqp', 'sqp_tvlqr', 'base_policy', 'base_cem'):
        p.error(f'unknown planner {kind}')
    base, variant = kind.startswith('base_'), 'rank' if rank else kind.removeprefix('base_')
    plans = variant in ('rank', 'cem', 'sqp', 'sqp_tvlqr')  # PlannerAgent variants
    options = dict(candidates=int(rank[1] or 16), keep=bool(rank[2])) if rank else {}
    if args.execute != 1 and kind != 'policy_only' or args.noise != 1 and kind.startswith('base_'):
        p.error('--execute is for policy_only, --noise for the goal policy')
    name = (kind+(f'_noise{args.noise:g}' if args.noise != 1 else '')
            +(f'_execute{args.execute}' if args.execute != 1 else ''))  # the results folder
    if kind in VARIANTS and candidates != 32:
        name += f'_n{candidates}'
    if args.cache_antithetic:
        name += '_cached'
    if args.draw_seed is not None:
        name += f'_draw{args.draw_seed}'
    policy = args.policy or args.pipeline/'checkpoints/policy.pt'
    torch.set_num_threads(2)
    with np.load(args.goals) as goals:
        scenes = sorted(map(int, goals['seeds']))
    assert len(scenes) == len(set(scenes)) == cfg['scene_count']
    seeds = cfg['policy_seeds']
    if args.draw_seed is None:
        tasks = [(scene, seed) for scene in scenes for seed in seeds]
    else:
        np.random.default_rng(args.draw_seed).shuffle(scenes)
        tasks = [(scene, seeds[(index + offset) % len(seeds)])
                 for offset in range(len(seeds)) for index, scene in enumerate(scenes)]
    tasks = tasks[:args.limit]
    if kind in VARIANTS:
        model = TransferPlanner(args.pipeline, kind, args.device, args.policy, args.noise,
                                cache_antithetic=args.cache_antithetic, candidates=candidates)
    elif plans:
        model = PlannerAgent(args.pipeline, variant, args.world_model, args.device, policy if base else None,
                             goal_policy=None if base else args.policy, noise=args.noise, **options)
    elif base:
        model = BasePolicyAgent(args.pipeline, policy, args.device)
    else:
        model = PolicyAgent(args.pipeline, args.device, args.policy, args.noise, args.execute)
    official.make_agent = lambda *a, **k: model
    clock = time_parts(model) if args.timing else {}
    for task, (scene, seed) in enumerate(tasks):
        if task % args.shards != args.shard_index:
            continue
        target = args.out/name/f'seed{seed}'/f'scene{scene}.json'
        if target.exists():
            continue
        model.scene_seed = scene
        # the course loop gives goal frames to a 'goal' agent only; 'df' is its plain-policy kind
        job = ('df' if kind == 'base_policy' else 'goal', str(policy), None, {}, scene,
               dict(target_count=cfg['target_count'], horizon=cfg['native_horizon'],
                    terminate_on_ground=cfg['terminate_on_ground']),
               cfg['resolution'], None, str(args.goals), seed)
        clock.update(dict.fromkeys(clock, 0.))
        t = time.monotonic()
        row = official.run_episode(job)
        row.update(policy_seed=seed, variant=name, wall_s=time.monotonic()-t, **clock)
        if kind in VARIANTS:
            row['num_candidate'] = candidates
        if args.cache_antithetic:
            row['decoder'] = 'cached_euler_fp32_cuda_graph'
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.partial')
        tmp.write_text(json.dumps(row, indent=2))
        tmp.replace(target)
        print(json.dumps(row), flush=True)
    rows = [json.loads(q.read_text()) for q in (args.out/name).glob('seed*/scene*.json')]
    done = {(r['scene_seed'], r['policy_seed']) for r in rows}
    if len(rows) != len(done):
        raise ValueError('Duplicate scene and seed in evaluation output')
    if done == set(tasks) and args.limit is None:
        result = dict(episodes=len(rows), mean_peak_boxes=sum(r['max_placed'] for r in rows)/len(rows),
                      **{f'at_least{k}': sum(r['max_placed'] >= k for r in rows) for k in (1, 2, 3, 4)},
                      official_successes=sum(bool(r['success']) for r in rows),
                      policy=str(policy),
                      world_model=str(args.world_model or args.pipeline/'checkpoints/wm.pt') if plans or kind in VARIANTS else None)
        if kind in VARIANTS:
            result['num_candidate'] = candidates
        (args.out/name/'summary.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
