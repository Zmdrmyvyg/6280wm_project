"""Run the course benchmark (Stage 5) with DinoWMPlanningAgent.

Takes --dino-ckpt and --dataset-meta, and forwards every other argument unchanged to
assignment.training.planning.evaluate, so the scenes, seeds, goals and report format are the
ones used for the course baselines. Reports go to <dino checkpoint path without .pt>-eval
unless --out-dir is given.

Run from the course repository root:

  python -m dinowm_baseline.evaluate \
    --dino-ckpt /data/swm/checkpoints/stack_dinowm/weights_epoch_10.pt \
    --dataset-meta /data/swm/datasets/stack-train.json \
    checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt \
    --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
    --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
    --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' --gpus 0,1 --workers 16
"""
import argparse
import json
import os
from pathlib import Path
import sys

from assignment.training.planning import evaluate as course

_course_init_worker = course.init_worker


def make_agent(kind, checkpoint, world_model, config):
    if kind != 'goal':
        raise ValueError('the DINO-WM planner needs --kind goal and --goals')
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in course._worker:
        course._worker.clear()
        from dinowm_baseline.agent import DinoWMPlanningAgent
        kwargs = dict(config)
        if world_model:
            kwargs.setdefault('world_model', world_model)
        course._worker[key] = DinoWMPlanningAgent(checkpoint, 'cuda', **kwargs)
    return course._worker[key]


def init_worker(counter, gpus):
    # Workers are spawned, so the agent factory has to be swapped inside each of them.
    _course_init_worker(counter, gpus)
    course.make_agent = make_agent


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--dino-ckpt', type=Path, required=True)
    p.add_argument('--dataset-meta', type=Path, required=True)
    args, rest = p.parse_known_args()
    os.environ['DINOWM_CKPT'] = str(args.dino_ckpt.resolve())
    os.environ['DINOWM_DATASET_META'] = str(args.dataset_meta.resolve())
    if '--out-dir' not in rest:
        rest += ['--out-dir', str(args.dino_ckpt.resolve().with_suffix(''))+'-eval']
    sys.argv = [sys.argv[0], *rest]
    course.init_worker = init_worker
    course.main()


if __name__ == '__main__':
    main()
