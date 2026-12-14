# Goal-policy improvements, planner comparisons and the DINO-WM baseline

Everything is in this folder, except the submitted configuration (commits a4e5bbe and 53a074e,
merged here: a `noise` option in `policy/` and `planner/controller.py`, goal frames encoded on reset
when no goal cache is given, `world_model/encoder.py` loading `encoder.pt` under transformers 5,
`scripts/evaluate_official.py`) and its reports in `../results/official/`. It extends branch
`dinowm-baseline` (the DINO-WM world model and the plain flow-matching policy are the same files).

**Main result:** `checkpoints/policy.pt` alone, with its flow-matching samples started from noise
of standard deviation 0.3 instead of 1, reaches **3.024 mean boxes** over the 900 benchmark
episodes (2.422 at 1). No retraining, no extra data, the same compute per decision. With the
lower noise, the planners on the Fourier model no longer add anything: SQP reaches 3.032
(+0.008 over the policy alone, 95% interval -0.058 to 0.076), SQP + TVLQR 3.022, CEM 2.972,
`rank` less. We submit SQP at noise 0.3, the best mean boxes among our configurations and the best
that uses the world model, within the compute limit (2.48 times the course planner).

**Official reports:** the course's `evaluate.py` run through `scripts/evaluate_official.py`
(commands in `../README.md`) gives, for the submitted SQP at 53a074e, `mean_max_placed` 3.050,
2.987 and 3.057 for sample seeds 0, 2 and 3, average **3.031**, with a mean `agent_s` of 79.1 s per
episode (one episode per GPU); 897 of the 900 episodes match our `evaluate_pipeline.py` run in every
field and 899 in `max_placed`. For the policy alone at a4e5bbe it gives 3.003, 3.017 and 3.053,
average **3.024**; `../results/official/` holds all six JSON reports. For the policy alone, all 900
episodes have the same `max_placed` as in our `evaluate_pipeline.py` run, 896 match in every
field (4 differ by a few grasp or lift steps, run-to-run floating-point differences). The
`agent_s` in these reports (57.7 s per episode) was measured with 24 episodes sharing two GPUs;
alone it is 14.9 s for a full episode, 0.47 times the course planner (table at the end).

| File | What it is |
|---|---|
| `pipeline_agent.py` | The repository's agents with our encoder (public DINOv2 weights, identical encodings), goal latents encoded on reset, and either world model. `--noise` goes through `DFPolicy.sample`'s `noise`, also for the planners' samples; `scaled_sample` adds goal guidance. `rank` is the course planner's rule: the best of N policy samples by predicted distance to the goal. |
| `evaluate_pipeline.py` | The 900 benchmark episodes as in `scripts/evaluate.py` (300 scenes x policy seeds 0, 2, 3), one JSON per episode, resumable, `summary.json` at the end. |
| `compare_runs.py` | Summary of a run and paired comparisons with others over the episodes they share (95% interval from resampling scenes). |
| `collect_rollouts.py`, `finetune_policy.py` | Self-imitation: run the goal policy on training-split scenes, fine-tune it on the segments in which it stacked a box. |
| `encode_cls.py`, `train_cls.py`, `compare_prediction.py` | The DINO-WM baseline: encoder, predictor and training, prediction error against the Fourier model. |
| `report_figures.py` | The report's figures (planners, compute, stages, prediction) from these results. |
| `agent.py`, `convert.py`, `evaluate.py`, `frames.py`, `train.py` | An earlier patch-level DINO-WM with the course policy (reference only). |
| `checkpoints/dinowm_cls.pt` | DINO-WM predictor on the 768-D latents (stable-worldmodel's `CausalPredictor`, 6 layers, 3 history frames, 19.4 M parameters), course demonstrations only. Validation loss 0.1749. |
| `checkpoints/base_fm_policy.pt.part-*` | Plain flow-matching policy (`policy.train_base` defaults, no goal input), EMA weights of step 90,000. |
| `checkpoints/goal_si60_policy.pt.part-*` | `policy.pt` fine-tuned for 6,000 steps on batches of 60% its own successful segments (1,000 rollouts on training scenes) and 40% demonstrations. |
| `checkpoints/goal_si30_policy.pt.part-*` | The same with 30% own segments. |
| `checkpoints/goal_si2_policy.pt.part-*` | Second round: `goal_si60` fine-tuned on the segments of both rounds (2,000 rollouts). Worse than `goal_si60`. |
| `scripts/` | Our server scripts and the full experiment log (`scripts/README.md`). |

Files over GitHub's 100 MB limit are split into parts.

## Run

From the repository root:

```bash
pip install "stable-worldmodel @ git+https://github.com/galilai-group/stable-worldmodel@21446f1" transformers
cd dinowm_baseline/checkpoints && for f in *.part-aa; do cat "${f%.part-aa}".part-* > "${f%.part-aa}"; done && cd ../..

# the best entry: policy.pt alone, noise 0.3
PYTHONPATH=third_party/course python -m dinowm_baseline.evaluate_pipeline --planner policy_only --noise 0.3 \
    --pipeline . --goals checkpoints/goals.npz --out runs/eval --shards N --shard-index i
# the same with SQP on the Fourier model, CEM on DINO-WM, or a fine-tuned policy
... --planner sqp --noise 0.3 ...
... --planner cem --world-model dinowm_baseline/checkpoints/dinowm_cls.pt ...
... --planner policy_only --policy dinowm_baseline/checkpoints/goal_si60_policy.pt ...

python dinowm_baseline/compare_runs.py runs/eval/policy_only_noise0.3 runs/eval/policy_only
```

Run each shard index from 0 to N-1 as its own process. Options:

- `--planner`: `policy_only`; `rank` (best of 16 samples; `rank64` of 64, `rank64+1` also keeps
  the previous winner); `cem`, `sqp`, `sqp_tvlqr` (the repository's planners); `base_policy`,
  `base_cem` (`policy_only` and `cem` with a plain policy from `--policy`).
- `--world-model dinowm_baseline/checkpoints/dinowm_cls.pt` for DINO-WM. Without it the planners
  use the Fourier model `checkpoints/wm.pt` (release `dino-fourier-dualview-91k`).
  `sqp_tvlqr` needs the Fourier model; `sqp` on DINO-WM takes the Jacobian by forward-mode
  differentiation and is too slow for the time limit.
- `--policy`: a goal policy in place of `checkpoints/policy.pt` (or the plain policy for `base_*`).
- `--noise S`: standard deviation of the noise the goal policy's samples start from (1 as in
  `DFPolicy.sample`); all planners except `base_*`.
- `--execute K` (`policy_only`): run the first K blocks of each sample (1 as in `configs/policy.yaml`).
- `--steps N`, `--guidance G`, `--smooth N` (`policy_only`): Euler steps per sample (10 in
  `configs/policy.yaml`); goal guidance, the velocity without the goal adapter extrapolated
  towards the one with it by G; each step the mean of the blocks the last N samples planned for it.
- `--limit N` (first N episodes only), `--timing` (split `agent_s` into encoder, policy, planner).

Results go to `<out>/<planner>[_noiseS][_executeK][_stepsN][_guidanceG][_smoothN]/seed*/scene*.json`.
Of this repository's assets, `checkpoints/policy.pt`, `count.pt`, `goals.npz` and (planners on
the Fourier model) `wm.pt` are read. Tested with the course repository at 9540172, this
repository at a4e5bbe, Python 3.11, torch 2.15, transformers 5.24.1, stable-worldmodel 0.1.1.

## Results

All on the 900 benchmark episodes or their first 300, rendered with EGL. Boxes are the highest
tower count in an episode (`max_placed`); success is the course evaluator's flag. Differences
are paired over the same episodes, with 95% intervals.

### Sampling noise of `policy.pt`, no planner

| Noise | Episodes | Mean boxes | >=1 | >=2 | >=3 | 4 | Success |
|---|---|---|---|---|---|---|---|
| 1 (default) | 900 | 2.422 | 96.6% | 81.9% | 48.0% | 15.8% | 8.2% |
| 0.7 | first 300 | 2.830 | 98.7% | 92.3% | 63.3% | 28.7% | 20.7% |
| 0.5 | 900 | 2.932 | 98.6% | 92.7% | 68.9% | 33.1% | 23.2% |
| 0.4 | first 300 | 2.923 | 98.7% | 93.7% | 66.3% | 33.7% | 25.7% |
| **0.3** | 900 | **3.024** | 99.3% | 93.2% | 72.3% | 37.6% | 28.4% |
| 0.2 | first 300 | 2.987 | 99.0% | 92.3% | 67.3% | 40.0% | 25.3% |
| 0 | first 300 | 2.920 | 100.0% | 88.0% | 68.0% | 36.0% | 27.0% |

- Noise 0.3 against 1: +0.602 (0.520 to 0.683); against 0.5: +0.092 (0.016 to 0.169); against
  SQP on the Fourier model at noise 1 (2.546): +0.479 (0.396 to 0.562). Seeds 0, 2, 3: 3.003,
  3.017, 3.053.
- 0.3 was picked on the first 300 episodes (0: 2.920, 0.3: 3.047, 0.5: 2.963, 0.7: 2.830). On
  the other 600 episodes, not used for the choice, it scores 3.013. Tried afterwards on the
  same 300: 0.2 scores 0.060 lower (-0.183 to 0.063), 0.4 0.123 lower (-0.240 to -0.003).
  Between 0 and 0.5 the differences are about the spread of 300 episodes; 0.3's 3.047 on the
  episodes it was picked on is likely a little high.
- At noise 0 the policy is deterministic: all three seeds play the same in every scene, so a
  failed attempt is repeated the same way.
- Why it helps, a guess not yet tested: the course demonstrations add noise to the scripted
  actions and the policy learned that spread; grasps need precision (in 12 failed episodes of
  `policy.pt` at noise 1 rerun with the simulator state logged, 10 of the 18 lost boxes were
  never lifted: the hand closed next to the box).

### Planners at noise 0.3 (Fourier model)

| Planner | Episodes | Mean boxes | >=1 | >=2 | >=3 | 4 | Success | Against no planner, same episodes |
|---|---|---|---|---|---|---|---|---|
| None | 900 | 3.024 | 99.3% | 93.2% | 72.3% | 37.6% | 28.4% | |
| `rank` (16 samples) | first 300 | 2.897 | 99.7% | 91.3% | 66.3% | 32.3% | 22.3% | -0.150 (-0.287 to -0.017) |
| CEM | 900 | 2.972 | 99.0% | 93.7% | 69.9% | 34.7% | 26.0% | -0.052 (-0.116 to 0.011) |
| SQP | 900 | 3.032 | 99.2% | 94.8% | 72.7% | 36.6% | 27.1% | +0.008 (-0.058 to 0.076) |
| SQP + TVLQR | 900 | 3.022 | 99.1% | 94.7% | 72.4% | 36.0% | 26.6% | -0.002 (-0.068 to 0.066) |

At noise 1 the same planners gain 0.09 to 0.12 over the policy alone. Lowering the noise raises
CEM by 0.457 and SQP by 0.487 (900 episodes), so their score now comes from the policy. SQP at
noise 0.3 is the best entry that uses a world model (seeds 0, 2, 3: 3.053, 2.987, 3.057); it
is 0.060 above CEM (-0.011 to 0.131). SQP + TVLQR (seeds 3.043, 2.983, 3.040) ends 893 of the
900 episodes with the same count as SQP and the other 7 lower (-0.010, -0.019 to -0.003).

### Other sampling changes at noise 0.3, no planner

| Change | Episodes | Mean boxes | >=1 | >=2 | >=3 | 4 | Success | Against noise 0.3 alone |
|---|---|---|---|---|---|---|---|---|
| None | first 300 | 3.047 | 99.7% | 92.3% | 75.3% | 37.3% | 28.7% | |
| 20 Euler steps (`--steps 20`) | first 300 | 2.937 | 98.3% | 93.3% | 67.0% | 35.0% | 25.0% | -0.110 (-0.243 to 0.020) |
| Goal guidance 1.5 (`--guidance 1.5`) | first 300 | 2.993 | 99.0% | 92.7% | 74.7% | 33.0% | 22.3% | -0.053 (-0.187 to 0.077) |
| Mean of the last 3 samples (`--smooth 3`) | first 300 | 3.050 | 99.0% | 92.7% | 70.3% | 43.0% | 31.0% | +0.003 (-0.133 to 0.133) |

None raises the mean. Smoothing trades: 4 boxes in 5.7 points more of the episodes (-1.7 to
13.0), 3 or more in 5.0 points fewer (-12.0 to 2.0).

### Self-imitation

| Policy | Noise | Episodes | Mean boxes | >=1 | >=2 | >=3 | 4 | Success |
|---|---|---|---|---|---|---|---|---|
| `goal_si30` | 1 | 900 | 2.452 | 95.8% | 81.6% | 50.7% | 17.2% | 10.7% |
| `goal_si60` | 1 | 900 | 2.532 | 96.1% | 82.7% | 52.0% | 22.4% | 13.3% |
| `goal_si60` | 0.5 | 900 | 2.874 | 97.1% | 90.6% | 66.8% | 33.0% | 23.8% |
| `goal_si2` | 1 | first 300 | 2.430 | 94.7% | 79.0% | 52.3% | 17.0% | 12.7% |

`goal_si60` gains 0.110 over `policy.pt` at noise 1 (0.022 to 0.196) but nothing at noise 0.5
(-0.058, -0.140 to 0.024): the two do the same job. The second round (`goal_si2`) scores 0.107
below `goal_si60` on the same 300 episodes. Running two blocks per sample (`--execute 2`,
`goal_si60`, first 300) gives 2.430 against 2.537.

### DINO-WM baseline (noise 1)

| Policy | Planner | World model | Mean boxes | >=1 | >=2 | >=3 | 4 | Success |
|---|---|---|---|---|---|---|---|---|
| `base_fm_policy.pt` | None | - | 1.849 | 87.4% | 60.2% | 28.8% | 8.4% | 5.7% |
| `base_fm_policy.pt` | CEM | `dinowm_cls.pt` | 1.917 | 89.0% | 63.0% | 29.9% | 9.8% | 4.7% |
| `policy.pt` | None | - | 2.422 | 96.6% | 81.9% | 48.0% | 15.8% | 8.2% |
| `policy.pt` | CEM | `dinowm_cls.pt` | 2.508 | 96.9% | 83.9% | 51.7% | 18.3% | 12.4% |
| `policy.pt` | CEM | Fourier | 2.516 | 96.6% | 83.8% | 51.7% | 19.6% | 11.0% |
| `policy.pt` | SQP | Fourier | 2.546 | 96.8% | 83.7% | 53.8% | 20.3% | 11.7% |

More runs (`rank`, SQP + TVLQR, rendering) are in `scripts/README.md`.

### Agent time

Each agent alone on one RTX A6000, the first benchmark scene with seeds 0, 2, 3
(`scripts/time_planners.sh`), scaled to a full episode of 359 decisions: an episode that
succeeds ends early, with fewer decisions (`agent_s` x 359 / ceil(steps / 5)). The rules allow 3
times the course planner, 95.7 s per episode here; SQP + TVLQR is over it at both noise levels.

| Agent | World model | `agent_s` per full episode, noise 1 | Noise 0.3 | Times the course planner |
|---|---|---|---|---|
| Course planner (16 candidates) | Course JEPA | 31.9 s | | 1.00 |
| `policy.pt` alone | - | 15.3 s | 14.9 s | 0.48, 0.47 |
| + `rank` (16 samples) | Fourier | 32.9 s | | 1.03 |
| + CEM | Fourier | 37.6 s | 37.0 s | 1.18, 1.16 |
| + CEM | DINO-WM | 52.3 s | | 1.64 |
| + SQP | Fourier | 81.4 s | 79.2 s | 2.55, 2.48 |
| + SQP | DINO-WM | 312.4 s | | 9.79 |
| + SQP + TVLQR | Fourier | 109.6 s | 106.1 s | 3.43, 3.33 |

Unscaled, as the course's reports average it over the episodes, the three timed episodes at
noise 0.3 take 13.0 s (policy alone), 34.9 s (CEM), 64.4 s (SQP) and 86.2 s (SQP + TVLQR).

### To disclose

The noise setting uses no extra data. The `goal_si*` policies were fine-tuned on rollouts on
training-split scenes (none of the benchmark scenes); the simulator's tower count and contacts
chose the training segments, while the policy still sees only camera latents and goal images.

SHA-256 of the joined files:

```
d2713ff717e16ae3a1b9fb368acb4b22ffbf5c21a79c357c7d4c762e7d43d817  dinowm_cls.pt
a6b0b4c63b92aa2b18d7acbad20fcaa1a74001c9bf9dadb77222dbbaef2f6279  base_fm_policy.pt
1d0d0bf530d660e53dd3169be2938af33ea71563bd465f232bdb7f7bbbe800aa  goal_si60_policy.pt
bef70538f9dd1c3f54866d0b6ece08ea3803b332043c0bfb8d1fa2e78c422fe8  goal_si30_policy.pt
99a7a934fecf591e1a7c35769b7aee199245c6e4b8e863650648df11a1d55581  goal_si2_policy.pt
```
