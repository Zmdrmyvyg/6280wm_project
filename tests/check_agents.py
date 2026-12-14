"""Exercise real checkpoints on synthetic frames on CPU. No simulator or episodes."""
import argparse
from contextlib import ExitStack
import os
from unittest.mock import patch

from planners.registry import catalog, resolve
from scripts.course import COURSE_ROOT, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='Run a synthetic decision for every design')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    inputs, _ = verify(COURSE_ROOT)
    import numpy as np
    import torch
    from assignment.training.planning import agent
    from assignment.training.training import jepa

    torch.set_num_threads(1)
    policy = agent.load_policy(inputs['policy'], 'cpu')
    model = jepa.load_model(inputs['world_model'], 'cpu')
    rng = np.random.default_rng(6280)
    frames = rng.integers(0, 256, (6, 128, 256, 3), dtype=np.uint8)
    smoke = {'goal', 'policy_only', 'continuation', 'bank_continuation', 'midpoint',
             'clean_prefix', 'timed', 'antithetic', 'antithetic_feedback'}
    decisions = 0
    # Share the same immutable weights across constructors to keep this check light.
    with ExitStack() as patches:
        patches.enter_context(patch.object(agent, 'load_policy', return_value=policy))
        patches.enter_context(patch.object(jepa, 'load_model', return_value=model))
        for index, name in enumerate(catalog(), 1):
            if args.all:
                print(f"[{index}/{len(catalog())}] {name}", flush=True)
            design = resolve(name, allow_stereo=True)
            planner = design.load()(inputs['policy'], 'cpu', world_model=inputs['world_model'],
                                    **design.config)
            if args.all or name in smoke:
                if design.kind == 'goal':
                    planner.reset(frames[2:], frames[0], 19)
                else:
                    planner.reset(19)
                block = planner.step(frames[1])
                if (block.shape != (5, 25) or block.dtype != np.float32
                        or not np.isfinite(block).all() or np.abs(block).max() > 1):
                    raise AssertionError(f'Invalid control block from {name}')
                decisions += 1
    print(f'Loaded {len(catalog())} presets. Validated {decisions} synthetic RGB decisions.')


if __name__ == '__main__':
    main()
