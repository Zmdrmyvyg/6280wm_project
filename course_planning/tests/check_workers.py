"""Check the production CLI and spawned workers with a simulator-free episode stub."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import course, evaluate


def native_stub(job):
    from assignment.training.planning import agent
    if agent.GoalPlanningAgent.__name__ != "named_planner" or job[3] != {"planner": "midpoint", "num_candidate": 16}:
        raise AssertionError("Named worker selection was lost")
    return dict(scene_seed=job[4], max_placed=1, success=False, steps=10, final_count=1,
                grasp_steps=1, lifted_steps=0, ground_falls=0, seconds=0.5, agent_s=0.2)


def fake_episode(job):
    # Run inside the spawned process, after GPU assignment and planner selection.
    from assignment.training.planning import agent

    kind, _, _, config, scene, task, resolution, _, _, _ = job
    if os.environ['MUJOCO_GL'] != 'osmesa' or os.environ['PYOPENGL_PLATFORM'] != 'osmesa':
        raise AssertionError('Renderer settings were lost')
    if task != course.TASK or resolution != 128:
        raise AssertionError('Unexpected course settings')
    if kind == 'goal':
        if agent.GoalPlanningAgent.__name__ != 'MidpointPolicyPlanningAgent' or config['candidates'] != 16:
            raise AssertionError('Worker did not receive the selected planner and budget')
    elif kind != 'df' or config:
        raise AssertionError('Unexpected baseline')
    return dict(scene_seed=scene, max_placed=2, success=False, steps=10, final_count=1,
                grasp_steps=1, lifted_steps=0, ground_falls=0, seconds=0.5, agent_s=0.2)


def main():
    course.verify(course.COURSE_ROOT)
    from assignment.training.planning import evaluate as released

    with TemporaryDirectory() as folder, patch.object(released, 'run_episode', fake_episode), \
            patch.dict(os.environ, MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa'):
        options = ['--out', folder, '--screen', '1', '--policy-seeds', '0', '2']
        evaluate.main([*options, '--planner', 'midpoint', '--num_candidate', '16'])
        evaluate.main([*options, '--planner', 'policy_only'])
        reports = [json.loads(p.read_text()) for p in Path(folder).rglob('report.json')]
        if len(reports) != 2 or {r['planner'] for r in reports} != {'midpoint', 'policy_only'}:
            raise AssertionError('Planner output collision')
        for row in reports:
            if (row['episodes'], row['mean_peak'], row['mean_final'], row['agent_ms_per_block']) != (2, 2, 1, 100):
                raise AssertionError('Unexpected summary')
        with patch.object(released, "run_episode", native_stub):
            evaluate.main(["--official", "--out", folder, "--planner", "midpoint", "--num_candidate", "16"])
            reports = list(Path(folder).glob("midpoint-n16/official/*.json"))
            if len(reports) != 3 or any(json.loads(p.read_text())["summary"]["mean_max_placed"] != 1 for p in reports):
                raise AssertionError("Expected three course-generated reports")
    print('Verified spawned worker selection, renderer, output isolation and metrics with a stub.')


if __name__ == '__main__':
    main()
