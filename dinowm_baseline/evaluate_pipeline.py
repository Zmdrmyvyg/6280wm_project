"""Run the teammate's benchmark with her policy and planner and our DINO-WM as the world model
(or, without --world-model, her own Fourier model, which sqp_tvlqr needs).
With --planner base_policy or base_cem a plain flow-matching policy (--policy) takes the place
of her goal policy.

Mirrors her scripts/evaluate.py: the 300 benchmark scenes x policy seeds 0/2/3 from her
configs/evaluation.yaml, the official episode loop, one JSON per episode (finished episodes are
skipped on re-run) and a summary.json once all 900 are there. Split the work over processes
with --shards N and a different --shard-index each (evaluate_pipeline.sh does that).

  python -m dinowm_baseline.evaluate_pipeline --planner cem --world-model data/ckpt/dinowm_cls/best.pt \
      --pipeline ../6280wm_project --goals data/ckpt/goals/goals.npz --out data/eval_pipeline/dinowm_cls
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
    timed(model.policy, 'sample', 'policy_s')
    model.step = step
    return clock


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--planner', required=True,
                   help='policy_only, rank, cem, sqp and sqp_tvlqr use her goal policy; base_policy and '
                        'base_cem are policy_only and cem with --policy instead. rank is the best of 16 '
                        'policy samples, rank64 of 64, rank64+1 of 64 and the previous winner')
    p.add_argument('--world-model', type=Path, help='best.pt from dinowm_baseline.train_cls (cem, base_cem); '
                                                    'without it her Fourier checkpoints/wm.pt is used')
    p.add_argument('--policy', type=Path, help='policy.pt from her policy.train_base (base_policy, base_cem); '
                                               'for the other planners a goal policy in place of hers')
    p.add_argument('--pipeline', type=Path, required=True, help='Checkout of 6280wm_project')
    p.add_argument('--goals', type=Path, required=True, help='The benchmark goals.npz')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--limit', type=int, help='Only the first N of the 900 episodes (for a quick check)')
    p.add_argument('--noise', type=float, default=1., help='Her goal policy (all planners but base_*): standard '
                                                         'deviation of the noise its samples start from (hers 1)')
    p.add_argument('--execute', type=int, default=1, help='policy_only: blocks of each sample run (hers 1)')
    p.add_argument('--steps', type=int, help='policy_only: Euler steps per sample (hers 10)')
    p.add_argument('--guidance', type=float, default=1., help='policy_only: goal guidance weight (1: none)')
    p.add_argument('--smooth', type=int, default=1,
                   help='policy_only: run the mean of the blocks the last N samples planned for each step')
    p.add_argument('--timing', action='store_true',
                   help="Also record encode_s and policy_s, the parts of each episode's agent_s spent in "
                        'the encoder and in policy sampling; the rest is the planner. Run alone on the GPU')
    args = p.parse_args()

    # Her packages go after the course repository on the path: `assignment` and `cube_pick`
    # must be this checkout, which has the hand meshes (same commit as her pinned copy).
    sys.path.append(str(args.pipeline.resolve()))
    import numpy as np
    import torch
    from assignment.training.planning import evaluate as official
    from common.config import load_config
    from dinowm_baseline.pipeline_agent import BasePolicyAgent, PlannerAgent, PolicyAgent

    cfg, kind = load_config('evaluation'), args.planner
    rank = re.fullmatch(r'rank(\d+)?(\+1)?', kind)
    if not rank and kind not in ('policy_only', 'cem', 'sqp', 'sqp_tvlqr', 'base_policy', 'base_cem'):
        p.error(f'unknown planner {kind}')
    base, variant = kind.startswith('base_'), 'rank' if rank else kind.removeprefix('base_')
    plans = variant in ('rank', 'cem', 'sqp', 'sqp_tvlqr')  # PlannerAgent variants
    options = dict(candidates=int(rank[1] or 16), keep=bool(rank[2])) if rank else {}
    alone = (args.execute, args.steps, args.guidance, args.smooth) != (1, None, 1., 1)
    if alone and kind != 'policy_only' or args.noise != 1 and kind.startswith('base_'):
        p.error('--execute, --steps, --guidance and --smooth are for policy_only, --noise for her goal policy')
    name = (kind+(f'_noise{args.noise:g}' if args.noise != 1 else '')
            +(f'_execute{args.execute}' if args.execute != 1 else '')
            +(f'_steps{args.steps}' if args.steps else '')
            +(f'_guidance{args.guidance:g}' if args.guidance != 1 else '')
            +(f'_smooth{args.smooth}' if args.smooth != 1 else ''))  # the results folder
    policy = args.policy or args.pipeline/'checkpoints/policy.pt'
    torch.set_num_threads(2)
    with np.load(args.goals) as goals:
        scenes = sorted(map(int, goals['seeds']))
    assert len(scenes) == len(set(scenes)) == cfg['scene_count']
    tasks = [(scene, seed) for scene in scenes for seed in cfg['policy_seeds']][:args.limit]
    model = (PlannerAgent(args.pipeline, variant, args.world_model, args.device, policy if base else None,
                          goal_policy=None if base else args.policy, noise=args.noise, **options) if plans
             else BasePolicyAgent(args.pipeline, policy, args.device) if base
             else PolicyAgent(args.pipeline, args.device, args.policy, args.noise, args.execute, args.steps,
                              args.guidance, args.smooth))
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
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.partial')
        tmp.write_text(json.dumps(row, indent=2))
        tmp.replace(target)
        print(json.dumps(row), flush=True)
    rows = [json.loads(q.read_text()) for q in (args.out/name).glob('seed*/scene*.json')]
    done = {(r['scene_seed'], r['policy_seed']) for r in rows}
    if done == set(tasks) and not args.limit:
        result = dict(episodes=len(rows), mean_peak_boxes=sum(r['max_placed'] for r in rows)/len(rows),
                      **{f'at_least{k}': sum(r['max_placed'] >= k for r in rows) for k in (1, 2, 3, 4)},
                      official_successes=sum(bool(r['success']) for r in rows),
                      policy=str(policy),
                      world_model=str(args.world_model or args.pipeline/'checkpoints/wm.pt') if plans else None)
        (args.out/name/'summary.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
