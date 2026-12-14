"""Evaluate all 300 scenes x 3 seeds by default,with resumable per-case JSON."""
import argparse,json,os,time
from pathlib import Path
from common.config import PROJECT_ROOT,load_config,add_course_path

from dinowm_baseline.transfer_config import VARIANTS, validate_budget


def run_transfer(args, cfg, kind, parser):
    # The trained-model pipeline encodes the supplied goals at reset and uses
    # Fourier weights from the selected release, independently of the 19k manifest.
    from dinowm_baseline.evaluate_pipeline import main as evaluate_pipeline

    count = 32 if args.num_candidate is None else args.num_candidate
    noise = 0.3 if args.noise is None else args.noise
    if kind == 'continuation':
        if not 3 <= count <= 32:
            parser.error('continuation takes 3 to 32 slots including one retained plan')
        kind = f'rank{count - 1}+1'
        options = []
    else:
        try:
            validate_budget(kind, count)
        except ValueError as error:
            parser.error(str(error))
        options = ['--num_candidate', str(count)]

    return evaluate_pipeline([
        '--planner', kind, '--pipeline', str(PROJECT_ROOT),
        '--goals', str(PROJECT_ROOT / cfg['goals']), '--out', str(args.out),
        '--device', args.device or cfg['device'], '--noise', str(noise),
        '--shards', str(args.shards), '--shard-index', str(args.shard_index), *options,
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    extra = ('continuation', *VARIANTS)
    parser.add_argument('--planner', choices=('policy_only', 'cem', 'sqp', 'sqp_tvlqr', *extra))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device')
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num_candidate', '--num-candidate', type=int,
                        help='Transferred planners only. Total trajectory slots including reuse (default 32).')
    parser.add_argument('--noise', type=float,
                        help='Transferred planners only. Initial noise standard deviation (default 0.3).')
    args = parser.parse_args(argv)
    cfg = load_config('evaluation')
    kind = args.planner or load_config('planner')['default']
    if not 0 <= args.shard_index < args.shards:
        parser.error('use --shards N and an index from 0 to N-1')
    add_course_path()
    if kind in extra:
        return run_transfer(args, cfg, kind, parser)
    if args.num_candidate is not None or args.noise is not None:
        parser.error('--num_candidate and --noise are for transferred planners only')

    import numpy as np
    import torch
    from scripts.verify_assets import verify
    verify()
    from assignment.training.planning import evaluate as official
    from policy.agent import Agent as PolicyAgent
    from planner.controller import Agent as PlannerAgent
    device=args.device or cfg['device'];torch.set_num_threads(2)
    with np.load(PROJECT_ROOT/cfg['goals']) as goals:scenes=sorted(map(int,goals['seeds']))
    assert len(scenes)==len(set(scenes))==cfg['scene_count']
    tasks=[(scene,seed) for scene in scenes for seed in cfg['policy_seeds']]
    model=(PolicyAgent(PROJECT_ROOT/'checkpoints/policy.pt',PROJECT_ROOT/'checkpoints/encoder.pt',device=device)
        if kind=='policy_only' else PlannerAgent(PROJECT_ROOT,kind,device=device))
    official.make_agent=lambda *a,**k:model
    for task,(scene,seed) in enumerate(tasks):
        if task%args.shards!=args.shard_index:continue
        target=args.out/kind/f'seed{seed}'/f'scene{scene}.json'
        if target.exists():
            row=json.loads(target.read_text());assert (row['scene_seed'],row['policy_seed'],row['variant'])==(scene,seed,kind);continue
        model.scene_seed=scene;model.diag_path=None
        job=('goal',str(PROJECT_ROOT/'checkpoints/policy.pt'),None,{},scene,
            dict(target_count=cfg['target_count'],horizon=cfg['native_horizon'],terminate_on_ground=cfg['terminate_on_ground']),
            cfg['resolution'],None,str(PROJECT_ROOT/cfg['goals']),seed)
        t=time.monotonic();row=official.run_episode(job)
        row.update(policy_seed=seed,variant=kind,wall_s=time.monotonic()-t)
        target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix('.partial');tmp.write_text(json.dumps(row,indent=2));tmp.replace(target)
        print(json.dumps(row),flush=True)
    rows=[json.loads(p.read_text()) for p in (args.out/kind).glob('seed*/scene*.json')]
    expected=set(tasks);actual={(r['scene_seed'],r['policy_seed']) for r in rows};assert len(actual)==len(rows) and actual<=expected
    result=dict(complete=actual==expected,episodes=len(rows),required=len(tasks),mean_peak_boxes=sum(r['max_placed'] for r in rows)/len(rows) if rows else None,at_least2=sum(r['max_placed']>=2 for r in rows),four=sum(r['max_placed']>=4 for r in rows),official_successes=sum(bool(r['success']) for r in rows))
    (args.out/kind/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
