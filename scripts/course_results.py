"""Recompute the paper's frozen-course tables from the archived episode logs.

From the goal-policy branch root run 'python -m scripts.course_results'.
Only NumPy is needed. No models, simulator, or GPU are used.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from course_planning.results.continuation.verify import validation_pairs

ROOT = Path(__file__).resolve().parents[1] / "course_planning" / "results"
CONTINUATION = {
    16: "campaign-03/full/continuation-full",
    32: "campaign-03/full/continuation-32",
    128: "campaign-06/full/continuation128",
}
FROZEN = {
    "timed": "full-policy-only",  # Historical directory name for Timed.
    "midpoint": "full-feedback-midpoint32",
    "clean_prefix": "full-feedback-clean-prefix32",
    "antithetic": "full-feedback-antithetic32",
    "antithetic_feedback": "full-feedback-antithetic-feedback32",
}


def read_runs(family):
    runs = defaultdict(dict)
    with (ROOT / family / "episodes.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            run = row["run"]
            key = int(row["scene_seed"]), int(row["sample_seed"])
            if key in runs[run]:
                raise ValueError(f"Duplicate {key} in {run}")
            runs[run][key] = row
    return dict(runs)


def peak(row):
    return int(row["max_placed"])


def seconds(rows):
    return fmean(float(r["agent_s"]) for r in rows)


def checked_run(runs, name):
    rows = runs[name]
    if rows.keys() != validation_pairs():
        raise ValueError(f"Expected all 300 validation scenes x seeds 0, 2, 3 in {name}")
    if any(not 0 <= peak(r) <= 4 or not 0 < int(r["steps"]) <= 1795 for r in rows.values()):
        raise ValueError(f"Invalid peak or episode length in {name}")
    return rows


def contrast(rows, reference):
    """Paired means and 95% percentile intervals, resampling scenes with all seeds."""
    if rows.keys() != reference.keys():
        raise ValueError("Cannot compare different scene/seed sets")
    deltas = [peak(rows[key]) - peak(reference[key]) for key in sorted(rows)]
    per_scene = np.asarray(deltas).reshape(300, 3).mean(axis=1)
    rng = np.random.default_rng(6280)
    draws = rng.choice(per_scene, (10_000, 300), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return f"{per_scene.mean():+.4f} [{low:+.4f}, {high:+.4f}]"


def matched_seconds(runs, name):
    """Ratio of mean episode times on the overlap, independent of block count."""
    campaign = name.split("/")[0]
    baseline = "baseline" if campaign == "campaign-03" else "baseline16"
    control = {}
    for group, count in (("screen", 36), ("validation", 90)):
        batch = runs[f"{campaign}/{group}/{baseline}"]
        if len(batch) != count or control.keys() & batch.keys():
            raise ValueError(f"Unexpected baseline overlap in {campaign}")
        control.update(batch)
    planner_s = seconds(runs[name][key] for key in control)
    base_s = seconds(control.values())
    return f"{planner_s:.4f} / {base_s:.4f} = {planner_s / base_s:.4f}x (n={len(control)})"


def describe(label, rows):
    peaks = Counter(map(peak, rows.values()))
    total = sum(map(peak, rows.values()))
    print(f"{label}: {total}/{len(rows)} = {total / len(rows):.4f}, "
          f"agent_s = {seconds(rows.values()):.4f}, zeros = {peaks[0]}, fours = {peaks[4]}")


def main():
    early = read_runs("continuation")
    later = read_runs("frozen")
    previous = None
    for n, name in CONTINUATION.items():
        rows = checked_run(early, name)
        describe(f"Continuation {n} fresh", rows)
        print("  matched planner / baseline agent_s:", matched_seconds(early, name))
        if previous is not None:
            print("  vs previous budget:", contrast(rows, previous))
        previous = rows

    full = {label: checked_run(later, name) for label, name in FROZEN.items()}
    for label, rows in full.items():
        describe(label, rows)
        if label != "timed":
            ref = "antithetic" if label == "antithetic_feedback" else "timed"
            print(f"  vs {ref}:", contrast(rows, full[ref]))

    midpoint = full["midpoint"].values()
    print("Midpoint zeros with at least five lift steps:",
          sum(peak(r) == 0 and int(r["lifted_steps"]) >= 5 for r in midpoint))
    print("Midpoint fours ending below four:",
          sum(peak(r) == 4 and int(r["final_count"]) < 4 for r in midpoint))

    independent = later["strict-amp32-t035-validation"]
    timed = later["strict-timed32-t035-validation"]
    if len(independent) != 48 or independent.keys() != timed.keys():
        raise ValueError("Mismatched timing pilot")
    describe("Pilot only, independent", independent)
    describe("Pilot only, timed", timed)


if __name__ == "__main__":
    main()
