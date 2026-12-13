"""The course's Stage 5 evaluate.py (third_party/course/assignment/training/planning/evaluate.py),
unchanged except for how it builds the agent. With --kind goal it runs this repository's goal
policy (policy/agent.py), given each --configs entry as keyword arguments; with --world-model
checkpoints/wm.pt and a "planner" entry (cem, sqp or sqp_tvlqr) it runs that planner on the
Fourier world model around the goal policy (planner/controller.py). It writes the course's JSON
report for every sample seed.

  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m scripts.evaluate_official checkpoints/policy.pt \
      --world-model checkpoints/wm.pt --kind goal --goals checkpoints/goals.npz --scenes 300 \
      --sample-seeds 0 2 3 --configs '{"planner": "sqp", "noise": 0.3}' --gpus 0 --workers 1 \
      --out-dir runs/official

One worker per GPU: the reports' agent_s grows with every other episode sharing the GPU.
"""
import hashlib
import json
import sys
from pathlib import Path

from common.config import PROJECT_ROOT, add_course_path

add_course_path()
from assignment.training.planning import evaluate as official  # noqa: E402

CHECKPOINTS = PROJECT_ROOT/'checkpoints'
# Release dino-fourier-dualview-91k: the manifest's wm.pt adapted further, to step 91,000
WORLD_MODEL_SHA256 = '1f50e3c62948f44e2ed5259d7a947cd542a9f764002b05d9e5efd826f37229ac'


def make_agent(kind, checkpoint, world_model, config):
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in official._worker:
        config = dict(config)
        planner = config.pop('planner', None)
        if kind != 'goal' or bool(planner) != bool(world_model):
            raise ValueError('this repository runs --kind goal; a "planner" needs --world-model, and the reverse')
        if Path(checkpoint).resolve() != (CHECKPOINTS/'policy.pt').resolve() or (
                world_model and Path(world_model).resolve() != (CHECKPOINTS/'wm.pt').resolve()):
            raise ValueError('the agents read checkpoints/policy.pt and checkpoints/wm.pt')
        official._worker.clear()
        if planner:
            from planner.controller import Agent
            agent = Agent(PROJECT_ROOT, planner, 'cuda', **config)
            agent.goal_cache = None  # the course's loop gives goal frames, no scene seed: encode them
        else:
            from policy.agent import Agent
            agent = Agent(checkpoint, CHECKPOINTS/'encoder.pt', 'cuda', **config)
        official._worker[key] = agent
    return official._worker[key]


# At import time: the evaluation workers are spawned and import this module again.
official.make_agent = make_agent


def sha256(name):
    return hashlib.sha256((CHECKPOINTS/name).read_bytes()).hexdigest()


if __name__ == '__main__':
    manifest = json.loads((CHECKPOINTS/'manifest.json').read_text())['files']
    planning = '--world-model' in sys.argv
    for name in ('policy.pt', 'encoder.pt') + (('count.pt',) if planning else ()):
        assert sha256(name) == manifest[name]['sha256'], f'Wrong checkpoint: {name}'
    if planning:
        assert sha256('wm.pt') == WORLD_MODEL_SHA256, 'Wrong checkpoint: wm.pt'
    official.main()
