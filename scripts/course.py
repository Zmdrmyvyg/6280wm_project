"""Bind a clean checkout of the released course environment to this evaluator."""
from hashlib import sha256
from itertools import count, islice
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COURSE_ROOT = Path(os.environ.get('CIS6280_ROOT', ROOT.parent / 'cis6280-final-project'))
COURSE_REVISION = '9540172640099ac764e3eeca52d09265dbb018fb'
FILES = {
    'policy': 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt',
    'world_model': 'checkpoints/jepa/smwm-c3/model.pt',
    'goals': 'dataset/goals/scripted-val300-every80/goals.npz',
    'simulator_assets': 'assets/sharpa/manifest.json',
}
RELEASE = {
    'policy': '8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3',
    'world_model': '26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa',
    'goals': '806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965',
    'simulator_assets': '949f761f29baf1f4707d80ac4ca71d3359074d5ef8b432f763e3e42b5807cb5e',
}
TASK = dict(target_count=4, horizon=1795, terminate_on_ground=False)
SEEDS = (0, 2, 3)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source_hash():
    h = sha256()
    for folder in ('planners', 'scripts'):
        for path in sorted((ROOT/folder).rglob('*')):
            if path.suffix in {'.py', '.json'}:
                h.update(str(path.relative_to(ROOT)).encode())
                h.update(digest(path).encode())
    return h.hexdigest()


def verify(root):
    """Hash the official evaluator, models, exact goal archive and hand assets before load."""
    def check(path, checksum):
        if digest(path) != checksum:
            raise ValueError(f'Course file differs from the pinned release: {path}')

    course_files = json.loads(Path(__file__).with_name('course_files.json').read_text())
    for path, checksum in course_files.items():
        check(root/path, checksum)
    inputs = {key: root/path for key, path in FILES.items()}
    for key, path in inputs.items():
        check(path, RELEASE[key])
    hand = inputs['simulator_assets']
    for item in json.loads(hand.read_text())['files']:
        check(hand.parent/item['path'], item['sha256'])

    sys.path.insert(0, str(root.resolve()))
    import numpy as np
    from assignment.training.data.signals import scene_split
    from assignment.training.planning import evaluate

    if Path(evaluate.__file__).resolve() != (root/'assignment/training/planning/evaluate.py').resolve():
        raise ValueError('A different course evaluator was already imported')
    official = list(islice((s for s in count(100000) if scene_split(s) == 'val'), 300))
    with np.load(inputs['goals']) as archive:
        if sorted(archive['seeds'].tolist()) != official:
            raise ValueError('Goal scenes differ from the 300 validation scenes')
    return inputs, official


def init_worker(counter, gpus, design, renderer, selector=None):
    """Only the spawned process uses the selected agent in the course episode loop."""
    from assignment.training.planning import evaluate

    # The released initializer assigns the GPU and sets EGL before any rendering.
    evaluate.init_worker(counter, gpus)
    os.environ['MUJOCO_GL'] = os.environ['PYOPENGL_PLATFORM'] = renderer
    if design.kind == 'goal':
        from assignment.training.planning import agent
        planner = design.load()
        if selector is None:
            agent.GoalPlanningAgent = planner
            return

        # Native reports use a compact preset identifier because the course
        # constructs a filename from every config key and value.
        def named_planner(checkpoint, device, *, world_model, **options):
            if options != selector:
                raise ValueError('Worker received a different planner selection')
            return planner(checkpoint, device, world_model=world_model, **design.config)

        agent.GoalPlanningAgent = named_planner
