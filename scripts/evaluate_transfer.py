"""Run only the goal-policy ports. The original team evaluation stays independent."""
import hashlib
import json
import os
from pathlib import Path
import time

from common.config import PROJECT_ROOT, load_config


def verify_transfer_assets(cfg):
    """Identify the 91k or packaged Fourier checkpoint without changing the original manifest."""
    folder = PROJECT_ROOT / "checkpoints"
    packaged = json.loads((folder / "manifest.json").read_text())
    files = packaged["files"]
    release = json.loads((folder / "fourier_91k.json").read_text())
    inputs = {
        folder / "policy.pt": files["policy.pt"]["sha256"],
        folder / "encoder.pt": files["encoder.pt"]["sha256"],
        PROJECT_ROOT / cfg["goals"]: cfg["goals_sha256"],
    }
    for path, expected in inputs.items():
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected {release['version']} input: {path}")
    with (folder / "wm.pt").open("rb") as source:
        wm_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if wm_hash == release["wm.pt"]["sha256"]:
        return release["version"]
    if wm_hash == files["wm.pt"]["sha256"]:
        return packaged["version"]
    raise ValueError("Unrecognized goal-policy Fourier checkpoint")


def run_name(planner, candidates, noise, cached):
    return f"{planner}_n{candidates}_noise{noise}" + ("_cached" if cached else "")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.partial")
    partial.write_text(json.dumps(data, indent=2))
    partial.replace(path)


def run(args, cfg):
    import numpy as np
    import torch
    from assignment.training.planning import evaluate as course
    from dinowm_baseline.transfer_planner import TransferPlanner

    release = verify_transfer_assets(cfg)
    name = run_name(args.planner, args.num_candidate, args.noise, args.cache_antithetic)
    folder = args.out / "goal_transfers" / release / name
    goals = PROJECT_ROOT / cfg["goals"]
    with np.load(goals) as archive:
        scenes = sorted(map(int, archive["seeds"]))
    seeds = cfg["policy_seeds"]
    if len(scenes) != 300 or len(set(scenes)) != 300 or seeds != [0, 2, 3]:
        raise ValueError("Expected 300 distinct validation scenes and policy seeds 0, 2, 3")
    tasks = [(scene, seed) for scene in scenes for seed in seeds]
    task = dict(target_count=cfg["target_count"], horizon=cfg["native_horizon"],
                terminate_on_ground=cfg["terminate_on_ground"])
    policy = PROJECT_ROOT / "checkpoints/policy.pt"
    torch.set_num_threads(2)
    model = TransferPlanner(PROJECT_ROOT, args.planner, args.device or cfg["device"],
                            noise=args.noise, candidates=args.num_candidate,
                            cache_antithetic=args.cache_antithetic)

    original = course.make_agent
    try:
        course.make_agent = lambda *a, **kw: model
        for index, (scene, seed) in enumerate(tasks):
            if index % args.shards != args.shard_index:
                continue
            path = folder / f"seed{seed}" / f"scene{scene}.json"
            if path.exists():
                continue
            job = ("goal", str(policy), None, {}, scene, task, cfg["resolution"], None,
                   str(goals), seed)
            start = time.monotonic()
            row = course.run_episode(job)
            row.update(policy_seed=seed, variant=name, num_candidate=args.num_candidate,
                       release=release, wall_s=time.monotonic() - start)
            write_json(path, row)
            print(json.dumps(row), flush=True)
    finally:
        course.make_agent = original

    rows = []
    for scene, seed in tasks:
        path = folder / f"seed{seed}" / f"scene{scene}.json"
        if not path.is_file():
            return
        row = json.loads(path.read_text())
        if (row["scene_seed"], row["policy_seed"], row["variant"], row["release"]) != (
                scene, seed, name, release):
            raise ValueError(f"Different run in {path}")
        rows.append(row)
    result = dict(variant=name, release=release, episodes=len(rows), num_candidate=args.num_candidate,
                  mean_peak_boxes=sum(r["max_placed"] for r in rows) / len(rows),
                  mean_agent_s=sum(r["agent_s"] for r in rows) / len(rows),
                  official_successes=sum(bool(r["success"]) for r in rows),
                  **{f"at_least{k}": sum(r["max_placed"] >= k for r in rows) for k in range(1, 5)})
    write_json(folder / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    print("Verified", verify_transfer_assets(load_config("evaluation")))
