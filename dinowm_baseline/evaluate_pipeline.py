"""Run the teammate's benchmark with her policy and planner and our DINO-WM as the world model.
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
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--planner', choices=['policy_only', 'cem', 'base_policy', 'base_cem'], required=True,
                   help='policy_only and cem use her goal policy; base_policy and base_cem are the '
                        'same two with --policy instead')
    p.add_argument('--world-model', type=Path, help='best.pt from dinowm_baseline.train_cls (cem, base_cem)')
    p.add_argument('--policy', type=Path, help='policy.pt from her policy.train_base (base_policy, base_cem)')
    p.add_argument('--pipeline', type=Path, required=True, help='Checkout of 6280wm_project')
    p.add_argument('--goals', type=Path, required=True, help='The benchmark goals.npz')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--limit', type=int, help='Only the first N of the 900 episodes (for a quick check)')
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
    base, cem = kind.startswith('base_'), kind.endswith('cem')
    policy = args.policy if base else args.pipeline/'checkpoints/policy.pt'
    torch.set_num_threads(2)
    with np.load(args.goals) as goals:
        scenes = sorted(map(int, goals['seeds']))
    assert len(scenes) == len(set(scenes)) == cfg['scene_count']
    tasks = [(scene, seed) for scene in scenes for seed in cfg['policy_seeds']][:args.limit]
    model = (PlannerAgent(args.pipeline, 'cem', args.world_model, args.device, policy if base else None) if cem
             else BasePolicyAgent(args.pipeline, policy, args.device) if base
             else PolicyAgent(args.pipeline, args.device))
    official.make_agent = lambda *a, **k: model
    for task, (scene, seed) in enumerate(tasks):
        if task % args.shards != args.shard_index:
            continue
        target = args.out/kind/f'seed{seed}'/f'scene{scene}.json'
        if target.exists():
            continue
        model.scene_seed = scene
        # the course loop gives goal frames to a 'goal' agent only; 'df' is its plain-policy kind
        job = ('df' if kind == 'base_policy' else 'goal', str(policy), None, {}, scene,
               dict(target_count=cfg['target_count'], horizon=cfg['native_horizon'],
                    terminate_on_ground=cfg['terminate_on_ground']),
               cfg['resolution'], None, str(args.goals), seed)
        t = time.monotonic()
        row = official.run_episode(job)
        row.update(policy_seed=seed, variant=kind, wall_s=time.monotonic()-t)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.partial')
        tmp.write_text(json.dumps(row, indent=2))
        tmp.replace(target)
        print(json.dumps(row), flush=True)
    rows = [json.loads(q.read_text()) for q in (args.out/kind).glob('seed*/scene*.json')]
    done = {(r['scene_seed'], r['policy_seed']) for r in rows}
    if done == set(tasks) and not args.limit:
        result = dict(episodes=len(rows), mean_peak_boxes=sum(r['max_placed'] for r in rows)/len(rows),
                      **{f'at_least{k}': sum(r['max_placed'] >= k for r in rows) for k in (1, 2, 3, 4)},
                      official_successes=sum(bool(r['success']) for r in rows),
                      policy=str(policy), world_model=str(args.world_model) if cem else None)
        (args.out/kind/'summary.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
