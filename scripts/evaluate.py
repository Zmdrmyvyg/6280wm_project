"""Run a named planner with the frozen CIS 6280 release. Default to 900 episodes."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

from planners.registry import catalog, resolve
from scripts import benchmark, course


def list_planners():
    for name, entry in catalog().items():
        design = resolve(name, allow_stereo=True)
        label = 'diagnostic' if design.diagnostic else design.family
        print(f'{name:36} {label:13} {design.max_candidates:2}  {entry["description"]}')


def output_folder(args, design):
    tag = f'{design.name}-n{design.max_candidates}'
    if design.historical:
        tag = f'{design.name}-historical-fresh{design.config["candidates"]}'
    scope = 'official' if args.official else 'full'
    if args.screen:
        seeds = '-'.join(map(str, args.policy_seeds))
        scope = f'screen{args.screen}-draw{args.draw_seed}-seeds{seeds}'
    return args.out/tag/scope


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list-planners', '--list', action='store_true',
                   help='show the name, family, default total slots and design')
    p.add_argument('--planner', help='name from --list-planners')
    p.add_argument('--num_candidate', '--num-candidate', type=int, metavar='N',
                   help='total slots per decision, including retained plans, up to 32')
    p.add_argument('--historical', action='store_true',
                   help='replay early campaigns where N counts only fresh policy samples')
    p.add_argument('--allow-stereo', action='store_true',
                   help='enable the separate calibrated controller archive')
    p.add_argument('--out', type=Path, default=Path('runs/eval'), help='parent of per-design results')
    p.add_argument('--course-root', type=Path, default=course.COURSE_ROOT,
                   help='course checkout (defaults to CIS6280_ROOT or sibling cis6280-final-project)')
    p.add_argument('--official', action='store_true',
                   help='use the course main() for three native 300-scene reports, without resume')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--full', action='store_true', help='all 300 scenes and 3 policy seeds (default)')
    modes.add_argument('--screen', type=int, metavar='N', help='sample N scenes for a separate screen')
    p.add_argument('--draw-seed', type=int, default=6280, help='scene draw for --screen')
    p.add_argument('--policy-seeds', type=int, nargs='+', help='screen seeds (default 0)')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--gpus', default='0', help='comma-separated physical GPU ids')
    p.add_argument('--video', action='store_true', help='save a video for each new episode')
    p.add_argument('--usd-per-hour', type=float, help='optional cost estimate from active wall time')
    actions = p.add_mutually_exclusive_group()
    actions.add_argument('--dry-run', action='store_true', help='print the resolved run without loading dependencies')
    actions.add_argument('--check', action='store_true', help='verify course files and import the planner, no simulation')
    args = p.parse_args(argv)
    if args.list_planners:
        return list_planners()
    if not args.planner:
        p.error('choose --planner NAME or --list-planners')
    if args.official and (args.screen is not None or args.usd_per_hour is not None or args.video):
        p.error('--official is for full runs. Screens, video and cost estimates use the resumable runner.')
    if args.screen is not None and not 1 <= args.screen <= 300:
        p.error('--screen must be between 1 and 300')
    if args.policy_seeds and not args.screen:
        p.error('--policy-seeds is for screens only. Full runs always use 0, 2 and 3.')
    args.policy_seeds = args.policy_seeds or ([0] if args.screen else list(course.SEEDS))
    if min(args.policy_seeds) < 0 or len(set(args.policy_seeds)) != len(args.policy_seeds):
        p.error('policy seeds must be nonnegative and distinct')
    if args.draw_seed < 0 or args.workers <= 0:
        p.error('use a nonnegative draw seed and at least one worker')
    if args.usd_per_hour is not None and (not math.isfinite(args.usd_per_hour) or args.usd_per_hour < 0):
        p.error('invalid hourly rate')
    args.renderer = os.environ.get('MUJOCO_GL', os.environ.get('PYOPENGL_PLATFORM', 'egl'))
    if args.renderer not in ('egl', 'osmesa'):
        p.error('set MUJOCO_GL to egl or osmesa')
    try:
        args.gpus = list(map(int, args.gpus.split(',')))
        if min(args.gpus) < 0:
            raise ValueError('GPU ids must be nonnegative')
        design = resolve(args.planner, args.num_candidate, historical=args.historical,
                         allow_stereo=args.allow_stereo)
        folder = output_folder(args, design)
        if args.dry_run or args.check:
            if args.check:
                course.verify(args.course_root)
                design.load()
            print(json.dumps(dict(design=asdict(design), episodes=(args.screen or 300)*len(args.policy_seeds),
                                  policy_seeds=args.policy_seeds, renderer=args.renderer,
                                  runner="course.main" if args.official else "resumable",
                                  release_verified=args.check, output=str(folder)), indent=2))
            return
        benchmark.run(args, design, folder)
    except (ValueError, FileNotFoundError, ModuleNotFoundError, BlockingIOError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
