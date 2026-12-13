"""The course's Stage 5 evaluate.py (third_party/course/assignment/training/planning/evaluate.py),
unchanged except for how it builds the agent: with --kind goal it runs this repository's goal
policy alone (policy/agent.py), given each --configs entry as keyword arguments. It writes the
course's JSON report for every sample seed.

  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m scripts.evaluate_official checkpoints/policy.pt \
      --kind goal --goals checkpoints/goals.npz --scenes 300 --sample-seeds 0 2 3 \
      --configs '{"noise": 0.3}' --gpus 0 --workers 12 --out-dir runs/official
"""
import hashlib
import json

from common.config import PROJECT_ROOT, add_course_path

add_course_path()
from assignment.training.planning import evaluate as official  # noqa: E402


def make_agent(kind, checkpoint, world_model, config):
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in official._worker:
        if kind != 'goal' or world_model:
            raise ValueError('this repository runs --kind goal, without --world-model')
        from policy.agent import Agent
        official._worker.clear()
        official._worker[key] = Agent(checkpoint, PROJECT_ROOT/'checkpoints/encoder.pt', 'cuda', **config)
    return official._worker[key]


# At import time: the evaluation workers are spawned and import this module again.
official.make_agent = make_agent

if __name__ == '__main__':
    manifest = json.loads((PROJECT_ROOT/'checkpoints/manifest.json').read_text())['files']
    for name in ('policy.pt', 'encoder.pt'):  # what the policy alone loads (scripts.verify_assets: all)
        digest = hashlib.sha256((PROJECT_ROOT/'checkpoints'/name).read_bytes()).hexdigest()
        assert digest == manifest[name]['sha256'], f'Wrong checkpoint: {name}'
    official.main()
