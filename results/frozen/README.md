# Frozen planning results

Each full score averages the peak supported stack across the 300 released validation scenes and sample seeds `0`, `2` and `3`. These five planners use 32 candidate slots, the released policy, world model and goal archive, and the course episode loop. The target was 2,250 total peak boxes. Midpoint led this group with 2,054.

| Planner | Episodes | Peak sum | Mean peak | Mean final | Agent ms per block | Session hours | VM estimate at audit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `midpoint` | 900 | 2,054 | 2.2822 | 1.7056 | 208.34 | 6.91 | $26.81 |
| `clean_prefix` | 900 | 1,985 | 2.2056 | 1.6678 | 393.24 | 11.03 | $35.80 |
| `timed` | 900 | 1,981 | 2.2011 | 1.6211 | 186.96 | 6.17 | $9.58 |
| `antithetic_feedback` | 900 | 1,919 | 2.1322 | 1.6178 | 179.05 | 5.86 | $20.60 |
| `antithetic` | 900 | 1,903 | 2.1144 | 1.5756 | 175.60 | 5.79 | $16.17 |

**Cost and timing.** Each dollar amount estimates cumulative VM uptime since boot at $0.70 per hour when that run was audited. These estimates include other work and idle time. Never sum them or treat them as bills for individual runs. Session time measures the evaluator's elapsed wall time. The five runs each used four workers. Agent milliseconds per block equal `1000 × sum(agent_s) / sum(ceil(steps / 5))` using the recorded episode times. GPU contention and worker count influence these measurements.

## Reading the archive

- [runs.csv](runs.csv) has one row per completed run. Filter `group=frozen` and `stage=full` for the table above. The 76 screens and 17 validations include repeated development cases. The paired columns compare each run with the recorded Timed full run on the same scene and sample seeds. Midpoint won 301 cases, tied 314 and lost 285. Repeated simulations can vary. For example, Timed's separate 48-case validation and its full run disagree on 25 peak counts.
- [episodes.csv](episodes.csv) retains every measured field from 7,450 completed episodes across 110 runs. The key is `(run, scene_seed, sample_seed)`. The score comes from `max_placed`. The terminal stack count and task-success flag are separate fields. A blank first-placement step means no placement. Stage steps are JSON arrays.
- [manifests.json](manifests.json) records scene lists, source and asset hashes, course revision and runtime. Numeric panel IDs reproduce the scenes with `sorted(np.random.default_rng(panel).choice(all_scenes, size=n, replace=False))`. Use the recorded lists as authoritative. The `all` panel covers all 300 scenes. The configuration and sample seeds are in [runs.csv](runs.csv). The course `goal` control used its default 16 proposals. Three early screens lack runtime and hand-asset hash records, and used the runner labeled `early/experiment.py`. Source hashes identify the original snapshots before packaging.
- [full_audits.json](full_audits.json) records the original checks, replay comparisons and available policy checks. [selections.json](selections.json) preserves the historical selection criteria and draw records. Paths under `outputs/` identify original runs or artifacts. Some selections reserved future screens that never ran, including History → CleanPrefix. No score is assigned to reservations or to the empty `screen-path-a` journal.

Nine timing and observation probes (22 episodes) have `group=diagnostic` and a blank planner name. Three stereo runs (940 episodes) have `group=stereo_excluded`. The stereo grasp-memory experiment used fixed camera calibration and direct hand control. Its 900-episode mean of 3.5944 is excluded from the frozen-policy ranking.

## Offline verification

From the repository root, run the following command with standard Python.

```bash
python -m results.frozen.verify
```

The check derives the official validation scenes from the course split rule, rejects duplicate or missing pairs, verifies episode digests and recomputes the scores and timing metrics. The `journal_sha256` fields identify the original journals, including their local manifests. The offline check uses `episodes_sha256` over the portable rows. It requires no checkpoints or simulator.
