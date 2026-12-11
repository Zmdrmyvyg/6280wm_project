"""Collect rollouts of her goal policy (or a fine-tuned one, --policy) on training scenes, for
fine-tuning it on its own successful attempts. The episode loop is the benchmark's (the course's run_episode), with
scripted subgoals that the course's goals.py renders for training scenes. Saved per episode:
for every decision the raw latent of the camera frame (as in latents.f16) and the executed
action block; for every control step the tower count and which boxes are held off the table.
The simulator values only decide which segments are trained on. From the course repository root:

  python -m dinowm_baseline.collect_rollouts --pipeline ../6280wm_project \
      --goals data/selfimprove/goals_train/goals.npz --out data/selfimprove/rollouts --shards 32 --shard-index 0
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pipeline', type=Path, required=True, help='Checkout of 6280wm_project')
    p.add_argument('--goals', type=Path, required=True, help='goals.npz from assignment.training.planning.goals')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--policy', type=Path, help='Goal policy checkpoint (default her checkpoints/policy.pt)')
    p.add_argument('--seed', type=int, default=0, help='Policy seed, as the benchmark seeds')
    p.add_argument('--device', default='cuda')
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    args = p.parse_args()
    sys.path.append(str(args.pipeline.resolve()))
    import torch
    from assignment.training.data.signals import row_lifted
    from assignment.training.data.task import StackTaskEnv
    from assignment.training.planning import evaluate as official
    from common.config import load_config
    from dinowm_baseline.pipeline_agent import PolicyAgent

    cfg = load_config('evaluation')
    model = PolicyAgent(args.pipeline, args.device, args.policy)
    official.make_agent = lambda *a, **k: model
    torch.set_num_threads(2)
    decisions, controls = [], []
    env_step, agent_step = StackTaskEnv.step, model.step

    def traced(self, action):
        result = env_step(self, action)
        held = row_lifted(self.env.history[-1]) & ~np.asarray(self.members)
        controls.append((result[-1].get('count', 0), held))
        return result

    def recorded(frame):
        block = agent_step(frame)
        z = model.history[-1]*model.z_std+model.z_mean  # her agent keeps the z-scored latent
        decisions.append((z.half().cpu().numpy(), block.reshape(-1)))
        return block

    StackTaskEnv.step, model.step = traced, recorded
    with np.load(args.goals) as goals:
        scenes = [int(s) for s in goals['seeds']]
    args.out.mkdir(parents=True, exist_ok=True)
    for task, scene in enumerate(scenes):
        target = args.out/f'scene{scene}_seed{args.seed}.npz'
        if task % args.shards != args.shard_index or target.exists():
            continue
        decisions.clear(), controls.clear()
        job = ('goal', 'policy.pt', None, {}, scene,
               dict(target_count=cfg['target_count'], horizon=cfg['native_horizon'],
                    terminate_on_ground=cfg['terminate_on_ground']),
               cfg['resolution'], None, str(args.goals), args.seed)
        row = official.run_episode(job)
        row.update(policy_seed=args.seed)
        partial = args.out/f'.{target.name}'
        np.savez_compressed(partial, z=np.stack([d[0] for d in decisions]),
                            actions=np.stack([d[1] for d in decisions]).astype(np.float32),
                            count=np.array([c[0] for c in controls], np.int8),
                            held=np.stack([c[1] for c in controls]), row=json.dumps(row))
        partial.replace(target)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
