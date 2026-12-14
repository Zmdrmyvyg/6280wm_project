# DINO-WM baselines for the CIS 6280 stacking project

> Our server workflow and full experiment log, copied as it is on the server (2026-12-13).
> The scripts in this folder expect the server layout described below, with `dinowm_baseline/`
> inside the course repository. A summary of the results is in `../README.md`.

Two baselines. The first is the one compared with the teammate's system; the second came
earlier and is kept as a reference.

1. **DINO-WM in the teammate's pipeline.** Her policy, count head and planner run unchanged;
   only the world model is replaced by a DINO-WM predictor trained on her latents (two DINOv2
   CLS tokens per frame, the "DINO CLS" variant in Table 2 of the DINO-WM paper). Also run
   with a plain flow-matching policy in place of her goal-conditioned one.
2. **Patch-level DINO-WM with the course policy.** The stock stable-worldmodel DINO-WM
   (`scripts/train/prejepa.py`, unmodified) ranks the course policy's candidate action chunks
   in place of the course world model.

## Layout

- `cis6280-final-project/` — course repo at commit 9540172 (the one her repo pins) plus our
  `dinowm_baseline/` package.
  - Baseline 1: `encode_cls.py` (frames to her 768-D latents), `train_cls.py` (DINO-WM
    predictor on them), `pipeline_agent.py` (her agents with our world model, or a plain
    flow-matching policy), `evaluate_pipeline.py` (her 900-episode benchmark),
    `collect_rollouts.py` and `finetune_policy.py` (her goal policy fine-tuned on its own
    successful attempts).
  - Baseline 2: `convert.py` (shards to stable-worldmodel HDF5), `train.py` (stock training
    script plus early stopping, warm start, resuming), `agent.py`, `evaluate.py`, `frames.py`.
- `6280wm_project/` — the teammate's repo (private; readable by this account only) with
  `checkpoints/policy.pt` and `count.pt` from her release `best-2.370`, `wm.pt` (her Fourier
  world model) and `encoder.pt` from `dino-fourier-dualview-91k`.
- `stable-worldmodel/` — upstream clone, untouched.
- `data/` — link to a folder on the server's data disk (`/data3`): venv, latents, datasets,
  checkpoints, logs. `cache/raw/` (home disk) holds shards in transit.

## Baseline 1: DINO-WM in the teammate's pipeline

```bash
# data/dino_cls_her/latents.f16 (11 GB) comes from the teammate's archive
# dinov2_initial_dualview_latents.zip; `GPU=1 ./fetch_encode.sh` recomputes it into data/dino_cls
cd cis6280-final-project && CUDA_VISIBLE_DEVICES=1 ../data/venv/bin/python -m dinowm_baseline.train_cls \
    --latents ../data/dino_cls_her --cache ../data/jepa-cache-4cube-20k \
    --stats ../6280wm_project/checkpoints/policy.pt --out ../data/ckpt/dinowm_cls && cd ..
PLANNER=policy_only GPUS="0" ./evaluate_pipeline.sh                    # her policy alone
PLANNER=cem NAME=dinowm_cls WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh   # her CEM planner on our DINO-WM

# the same two with a plain flow-matching policy (no goal input) in place of her goal policy
cd 6280wm_project && CUDA_VISIBLE_DEVICES=1 ../data/venv/bin/python -m policy.train_base \
    --cache ../data/jepa-cache-4cube-20k --latents ../data/dino_cls_her --out ../data/ckpt/base_fm && cd ..
PLANNER=base_policy POLICY=base_fm WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh               # alone
PLANNER=base_cem POLICY=base_fm NAME=dinowm_cls WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh  # her CEM on our DINO-WM

# for reference, her CEM on her own Fourier world model: NAME=fourier reads
# 6280wm_project/checkpoints/wm.pt (from her release dino-fourier-dualview-91k)
PLANNER=cem NAME=fourier WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh
PLANNER=base_cem POLICY=base_fm NAME=fourier WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh

# her other planners and the course's ranking rule, with her goal policy
PLANNER=sqp NAME=fourier WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh        # or NAME=dinowm_cls
PLANNER=sqp_tvlqr NAME=fourier WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh  # her world model only
PLANNER=rank NAME=fourier WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh       # best of 16 policy samples
PLANNER=rank NAME=dinowm_cls WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh
PLANNER=rank128+1 NAME=fourier WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh  # 128 samples and the previous winner
GPU=1 ./time_planners.sh  # agent time of each agent, alone on one GPU: data/eval_pipeline/timing/

# her goal policy fine-tuned on its own successful attempts on training scenes
cd cis6280-final-project && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
../data/venv/bin/python -m assignment.training.planning.goals --out ../data/selfimprove/goals_train \
    --split train --start-seed 400000 --scenes 1000 --gpus 0,1 --workers 48
../data/venv/bin/python -m dinowm_baseline.collect_rollouts --pipeline ../6280wm_project \
    --goals ../data/selfimprove/goals_train/goals.npz --out ../data/selfimprove/rollouts  # or --shards
../data/venv/bin/python -m dinowm_baseline.finetune_policy --pipeline ../6280wm_project --own .6 \
    --cache ../data/jepa-cache-4cube-20k --latents ../data/dino_cls_her \
    --rollouts ../data/selfimprove/rollouts --out ../data/ckpt/goal_si60 && cd ..
GOAL=goal_si60 PLANNER=policy_only WORKERS=16 GPUS="0 1" ./evaluate_pipeline.sh  # data/eval_pipeline/goal_si60/
```

Results go to `data/eval_pipeline/`: one JSON per episode and a `summary.json` per planner.

Results over the 900 episodes (300 scenes x policy seeds 0, 2, 3). Boxes are the highest tower
count reached during an episode (`max_placed`); success is the course evaluator's own flag.

| Policy | Planner | World model | Mean boxes | >=1 | >=2 | >=3 | 4 | Success |
|---|---|---|---|---|---|---|---|---|
| Plain flow matching (`base_fm`) | None | - | 1.849 | 87.4% | 60.2% | 28.8% | 8.4% | 5.7% |
| Plain flow matching (`base_fm`) | Her CEM | DINO-WM (`dinowm_cls`) | 1.917 | 89.0% | 63.0% | 29.9% | 9.8% | 4.7% |
| Plain flow matching (`base_fm`) | Her CEM | Her Fourier | 1.888 | 88.1% | 63.8% | 29.6% | 7.3% | 4.0% |
| Her goal policy | None | - | 2.422 | 96.6% | 81.9% | 48.0% | 15.8% | 8.2% |
| Her goal policy | Her CEM | DINO-WM (`dinowm_cls`) | 2.508 | 96.9% | 83.9% | 51.7% | 18.3% | 12.4% |
| Her goal policy | Her CEM | Her Fourier | 2.516 | 96.6% | 83.8% | 51.7% | 19.6% | 11.0% |
| Her goal policy | Her SQP | Her Fourier | 2.546 | 96.8% | 83.7% | 53.8% | 20.3% | 11.7% |
| Her goal policy | Her SQP + TVLQR | Her Fourier | 2.536 | 96.8% | 83.3% | 53.3% | 20.1% | 11.7% |
| Her goal policy | `rank` (16 candidates) | DINO-WM (`dinowm_cls`) | 2.326 | 95.4% | 79.0% | 44.2% | 13.9% | 8.4% |
| Her goal policy | `rank` (16 candidates) | Her Fourier | 2.516 | 96.7% | 83.1% | 52.9% | 18.9% | 11.0% |
| Her goal policy | `rank128+1` (128 candidates and the previous winner) | Her Fourier | 2.176 | 95.0% | 74.1% | 38.8% | 9.7% | 5.3% |
| Her goal policy fine-tuned, 30% own (`goal_si30`) | None | - | 2.452 | 95.8% | 81.6% | 50.7% | 17.2% | 10.7% |
| Her goal policy fine-tuned, 60% own (`goal_si60`) | None | - | 2.532 | 96.1% | 82.7% | 52.0% | 22.4% | 13.3% |

What CEM on DINO-WM adds to each policy, paired over the 300 scenes:

| Policy | Gain in mean boxes (95% CI) | Seeds 0, 2, 3 alone | With CEM | Episodes better / equal / worse |
|---|---|---|---|---|
| Plain flow matching | 0.068 (-0.006 to 0.141) | 1.733, 1.930, 1.883 | 1.873, 1.927, 1.950 | 284 / 362 / 254 |
| Her goal policy | 0.086 (0.016 to 0.155) | 2.353, 2.453, 2.460 | 2.520, 2.433, 2.570 | 288 / 376 / 236 |

The two gains do not differ (0.018 apart, 95% CI -0.082 to 0.118). Her goal policy alone is
0.573 boxes above the plain policy alone (95% CI 0.473 to 0.674) and 0.506 above the plain
policy with CEM (95% CI 0.408 to 0.603).

The same CEM on her Fourier model, paired the same way: with her goal policy it gains 0.093
over the policy alone (95% CI 0.029 to 0.160) and is 0.008 above CEM on DINO-WM (95% CI -0.062
to 0.078); with the plain policy it gains 0.039 (-0.029 to 0.110) and is 0.029 below CEM on
DINO-WM (-0.103 to 0.044). Under CEM the two world models are not distinguishable.

Her SQP on her Fourier model, with her goal policy and paired the same way (seeds 0, 2, 3:
2.447, 2.620, 2.570): it gains 0.123 over the policy alone (95% CI 0.047 to 0.198) and is
0.030 above her CEM on the same model (-0.046 to 0.107) and 0.038 above CEM on DINO-WM
(-0.036 to 0.110). SQP is not distinguishable from CEM.

Her `sqp_tvlqr` on the same model (seeds 0, 2, 3: 2.433, 2.617, 2.557) gains 0.113 over the
policy alone (95% CI 0.037 to 0.191) and is 0.010 below `sqp` (-0.019 to -0.003). 854 of the
900 episodes play out exactly as under `sqp` (same grasp steps, placement steps, final count
and episode length); in the other 46 the peak count is the same in 39 and lower in 7 (by one
box in 6, by three in 1), never higher. The feedback step adds nothing here.

`rank` (of 16 policy samples, execute the one whose predicted final latent is closest to the
goal image), with her goal policy and paired the same way. On her Fourier model (seeds 0, 2,
3: 2.480, 2.537, 2.530) it gains 0.093 over the policy alone (95% CI 0.001 to 0.184) and
equals her CEM on the same model (0.000, -0.092 to 0.093). On DINO-WM (2.393, 2.300, 2.283) it
loses 0.097 against the policy alone (-0.187 to -0.006) and is 0.190 below `rank` on the
Fourier model (-0.278 to -0.102) and 0.182 below CEM on DINO-WM (-0.274 to -0.092). This is
the one setting where the two world models differ. A likely reason, not tested: `rank` chooses
among 16 different action chunks by the prediction at the end of the horizon, where the
Fourier model is the more accurate (prediction-error table below), while CEM only adds a small
correction to the first block of one chunk.

`rank128+1` is the team's planning-track planner on these models: 128 policy samples and the
previous winner, moved on by the block just executed (`PlannerAgent.rank` with `keep`). With
her goal policy and her Fourier model (seeds 0, 2, 3: 2.217, 2.143, 2.167) it is 0.340 below
`rank` with 16 samples (95% CI -0.431 to -0.248) and 0.247 below the policy alone (-0.344 to
-0.149). More search makes it worse here; with the course's policy and world model in the
planning track it helped (1.54 boxes with 16+1 candidates, 2.00 with 128+1). Which of the two
changes does it is not known: on the first 24 episodes `rank16+1` scored 2.083 and `rank32`
2.125 against 2.333 for `rank`, and neither difference is clear at that size.

With the plain policy the planner is still hers, unchanged: the plain policy supplies the
action chunk it corrects, so the goal images enter only through the planner's cost
(`PlannerAgent(policy=...)`). Check: with the correction switched off, the planner path
reproduces the plain policy's own episode exactly (scene 100035, policy seed 0).

The plain policy (`base_fm`) is her `policy.train_base` with its defaults (`base_training` in
her `configs/policy.yaml`): the course's flow-matching policy on her frozen-DINO latents, with
no goal input. It is the first stage of her policy, which she then fine-tuned with the goal
adapter; her own first-stage checkpoint is not published. Our run stopped by her early-stopping
rule at step 100,000 (3 h 12 min on one A6000); `policy.pt` is the EMA weights at step 90,000,
validation loss 0.2405. It is sampled with the same settings as her goal policy
(`pipeline_agent.BasePolicyAgent`).

What is the same as in her runs, and what is not:

- **Hers, unchanged**: `policy.pt`, `count.pt`, the latent cache the world model is trained on
  (`latents.f16`, SHA-256 as in her archive's README), and her code for the encoder module,
  policy, CEM planner and configuration; the course's episode loop; the 300 benchmark scenes
  and goal images (`goals.npz`, same SHA-256 as in her manifest); policy seeds 0, 2, 3.
- **Rebuilt, because her encoder file and goal latents are not published**: the encoder is her
  module loaded with the public `facebook/dinov2-small` weights; goal latents are encoded when
  an episode starts. Check: on the three shards we encoded ourselves (551,654 frames) our
  latents agree with hers (lowest cosine 0.999995; mean absolute difference 0.002 on values of
  typical size 1.9), the frame index has the SHA-256 recorded in her `count.pt`, and her count
  head is 99.3% accurate on our shard-0 latents against our labels.
- **Different on purpose**: the world model. Hers (Fourier dynamics) was also fine-tuned on
  exploration rollouts she collected in the simulator; ours sees the course demonstrations only.
- **Rendering**: EGL on the GPU here, as in the course's data collection and evaluator; OSMesa
  (software) in her runs. This changes the scores, see below.
- **Planners beyond her CEM**: her `sqp` also runs on DINO-WM; the Jacobian that her code has
  in closed form for the Fourier model is then taken by forward-mode differentiation
  (`pipeline_agent.terminal_jacobian`). Her `sqp_tvlqr` linearizes the Fourier model at every
  native step and runs with hers only. `rank` is the course planner's rule inside her pipeline
  (`PlannerAgent.rank`): of 16 policy samples, execute the one whose predicted final latent is
  closest to the goal image. Check: with all candidates tied it reproduces the policy alone
  exactly (scene 100035, policy seed 0).

Rendering, measured on the plain policy alone over the same 900 episodes
(`GL=osmesa PLANNER=base_policy POLICY=base_fm ./evaluate_pipeline.sh`, results in
`data/eval_pipeline/osmesa/`):

| Plain policy alone | Renderer | Mean boxes | >=1 | >=2 | >=3 | 4 | Success |
|---|---|---|---|---|---|---|---|
| Ours (`base_fm`) | EGL | 1.849 | 87.4% | 60.2% | 28.8% | 8.4% | 5.7% |
| Ours (`base_fm`) | OSMesa | 1.626 | 86.0% | 51.0% | 20.9% | 4.7% | 1.6% |
| Hers, as she reports it | OSMesa | 1.587 | 84.3% | 52.2% | 19.2% | 2.9% | 1.2% |

OSMesa costs 0.223 boxes (95% CI 0.137 to 0.311, paired over the scenes); the training frames
were rendered with EGL. Her goal policy alone likewise scores 2.318 in her runs and 2.422 here.
So the rows above compare with each other, not with numbers from her runs.

Prediction error next to her Fourier model, on the same 173,563 validation windows (1,991
episodes): mean squared error of the z-scored latent, both models starting from the same frame
and given the recorded actions (`python -m dinowm_baseline.compare_prediction`, output in
`data/eval_pipeline/prediction/val.json`):

| Blocks ahead | 1 (0.5 s) | 4 (2 s) | 16 (8 s) |
|---|---|---|---|
| DINO-WM (`dinowm_cls`) | 0.175 | 0.237 | 0.369 |
| Her Fourier model | 0.227 | 0.273 | 0.316 |
| Predicting no change | 0.360 | 0.641 | 1.066 |

DINO-WM is the more accurate up to 2 s and the Fourier model at 8 s; each difference is known
to within 0.002 (95% interval over episodes). DINO-WM also sees the two frames before the
current one, as it does when planning.

Agent time, each agent alone on one RTX A6000 (`time_planners.sh`: the first benchmark scene,
policy seeds 0, 2, 3, one process at a time; results in `data/eval_pipeline/timing/`).
`agent_s` is the time inside `agent.step`, here for a full episode of 1,795 native steps
(359 decisions); `--timing` splits it into encoder, policy sampling and the rest, which is the
planner with its world-model queries. The grading rules count a configuration only up to 3
times the `agent_s` of the course planner, which is 31.9 s here:

| Agent | World model | `agent_s` per episode | Times the course planner | Per decision: encoder | Policy | Planner |
|---|---|---|---|---|---|---|
| Course policy alone | - | 14.4 s | 0.45 | | | |
| Course planner (16 candidates) | Course JEPA | 31.9 s | 1.00 | | | |
| Her goal policy alone | - | 15.3 s | 0.48 | 5 ms | 38 ms | - |
| + `rank` (16 candidates) | Her Fourier | 32.9 s | 1.03 | 5 ms | 73 ms | 14 ms |
| + `rank` (16 candidates) | DINO-WM | 36.8 s | 1.15 | 5 ms | 74 ms | 24 ms |
| + `rank32+1` (32 and the previous winner) | Her Fourier | 37.6 s | 1.18 | 5 ms | 83 ms | 17 ms |
| + `rank64+1` | Her Fourier | 54.2 s | 1.70 | 5 ms | 118 ms | 28 ms |
| + `rank128+1` | Her Fourier | 85.2 s | 2.67 | 5 ms | 193 ms | 40 ms |
| + her `cem` | Her Fourier | 37.6 s | 1.18 | 5 ms | 37 ms | 63 ms |
| + her `cem` | DINO-WM | 52.3 s | 1.64 | 5 ms | 37 ms | 104 ms |
| + her `sqp` | Her Fourier | 81.4 s | 2.55 | 5 ms | 36 ms | 188 ms |
| + her `sqp` | DINO-WM (autodiff) | 312.4 s | 9.79 | 5 ms | 36 ms | 829 ms |
| + her `sqp_tvlqr` | Her Fourier | 109.6 s | 3.43 | 5 ms | 36 ms | 267 ms |

With the same planner, the planner's share is 1.7 times shorter with the Fourier model under
`rank` and `cem` and 4.4 times shorter under `sqp` (whole agent: 1.1, 1.4 and 3.8 times). `sqp`
on DINO-WM and `sqp_tvlqr` are over the limit of 3. The `agent_s` in the 900-episode runs above
is not comparable: there 24 processes share the two GPUs.

`sqp_tvlqr` takes 35% more agent time than `sqp` and does not score higher (see above).

Where the boxes are lost (2026-12-10, from the saved episodes of her goal policy with her SQP
on her Fourier model; the policy alone looks the same). Each box is stacked in a narrow time
window set by the goal timetable (median step 300, 650, 1041, 1463 for boxes 1 to 4), reached
by 96.8%, 83.7%, 53.8% and 20.3% of the episodes; an episode that misses a box does not try it
again (those that stop at 2 boxes have a median of 1,138 steps left). The outcome is mostly
chance, not the scene: the best of the 3 seeds per scene averages 3.34 boxes. In 12 failed
episodes of the policy alone rerun with the simulator state logged, 10 of the 18 lost boxes
were never lifted (the hand closes next to the box, leaves empty and goes through the placing
motion; the box stays within 6 cm of where it was), 5 were dropped on the way, 3 other.

A retry does not recover them, even with a perfect failure signal. Feasibility test on the
first 150 episodes (policy alone; the signal "no box in the hand 22 s into the box's window"
taken from the simulator, so not a valid benchmark entry; then the goal timetable is set back
to the start of that window, once per window): 2.467 boxes against 2.493 without (difference
-0.027, 95% CI -0.100 to 0.047). Of 126 retries, 21 had a box in the hand at the next check.
The distance between the frame's latent and the goal's does not show a missed grasp either
(0.38 to 0.43 after one, 0.2 to 0.5 in normal progress).

Fine-tuning her goal policy on its own successes (filtered self-imitation, 2026-12-10). Her
policy alone ran on 1,000 training-split scenes (seeds 400000 to 401263 by the course's scene
split, so no benchmark scene), with scripted subgoals rendered by the course's
`planning/goals.py` as for the benchmark, policy seed 0 (`collect_rollouts.py`; 2.439 boxes on
average). From each rollout `finetune_policy.py` keeps, for every box that was stacked and is
in the tower again 3 to 8 s later, the decisions from 6 s before its last pick-up until it was
placed (third and fourth boxes twice): 104,453 training windows from 900 rollouts, 10,522
from the other 100 for validation. The simulator's tower count and contacts only choose these
segments; the policy still sees camera latents and goal images only. From her `policy.pt`,
6,000 steps (12 minutes on one A6000; AdamW 1e-4, cosine schedule, EMA weights), each
batch 30% or 60% from these windows and the rest from her demonstration windows (hindsight
goals 1 to 16 blocks ahead, as in her training). Validation loss on her demonstrations 0.2384
before, 0.2392 and 0.2406 after; on the held-out own windows 0.1539 before, 0.1388 and 0.1383.

Paired as above, `goal_si60` alone (seeds 0, 2, 3: 2.490, 2.593, 2.513) gains 0.110 over her
policy alone (95% CI 0.022 to 0.196; 345 / 288 / 267 episodes better / equal / worse) and is
0.080 above `goal_si30` (0.000 to 0.160), which gains 0.030 (-0.056 to 0.117). It equals her
planners on her Fourier model at the agent time of the policy alone: 0.017 above CEM (-0.067
to 0.102) and 0.013 below SQP (-0.094 to 0.068). The gain is mostly in the last box (4 boxes
in 22.4% of the episodes against 15.8%). Extra data to disclose: the 1,000 rollouts on
training scenes.

Narrower sampling noise (2026-12-11/12, `NOISE=0.3`, nothing retrained). Her goal policy's
flow-matching samples start from Gaussian noise of standard deviation 1; started from 0.3
(`DFPolicy.sample`'s `noise` option, commit a4e5bbe) her policy alone reaches 3.024 boxes over the 900 episodes
(seeds 0, 2, 3: 3.003, 3.017, 3.053; 4 boxes in 37.6%, official successes 28.4%): 0.602 above
her policy at noise 1 (95% CI 0.520 to 0.683) and 0.479 above her SQP (0.396 to 0.561). On the
first 300 episodes, by noise: 0: 2.920, 0.2: 2.987, 0.3: 3.047, 0.4: 2.923, 0.5: 2.963, 0.7:
2.830, 1: 2.440. Between 0 and 0.5 the differences are about the spread of 300 episodes, and
0.3, picked as the best of these on the same episodes, is likely a little high there. At noise
0.3 her planners on her Fourier model add nothing to the policy alone (900 episodes, paired):
CEM 2.972 (-0.052, -0.116 to 0.011), SQP 3.032 (+0.008, -0.058 to 0.076), SQP + TVLQR 3.022
(-0.002, -0.068 to 0.066; 893 of 900 episodes end as under SQP); `rank` on the first 300 is
0.150 below (-0.287 to -0.017). Agent time alone on GPU 1 as above, for a full episode: policy 14.9 s (0.47 of
the course planner), CEM 37.0 s (1.16), SQP 79.2 s (2.48), SQP + TVLQR 106.1 s (3.33, over the
limit at this noise too). Other sampling changes at noise 0.3, first 300 episodes against 3.047:
20 Euler steps (`STEPS=20`) 2.937 (-0.110, -0.243 to 0.020), goal guidance 1.5 (`GUIDANCE=1.5`)
2.993 (-0.053, -0.187 to 0.077), each step the mean of the blocks the last 3 samples planned
for it (`SMOOTH=3`) 3.050 (+0.003, -0.133 to 0.133; 4 boxes in 43.0% against 37.3%, 3 or
more in 5.0 points fewer).

The course's `evaluate.py` (2026-12-13): `6280wm_project/scripts/evaluate_official.py` at commit
a4e5bbe runs the course's Stage 5 evaluator unchanged except for the agent (her goal policy
alone, `--configs '{"noise": 0.3}'`; `data/logs/.official_run.sh`, 46 minutes with 24 workers on
both GPUs). Its reports, in `data/eval_official/`: `mean_max_placed` 3.003, 3.017 and 3.053 for
sample seeds 0, 2 and 3, average 3.024, with the same `max_placed` as the run above in all 900
episodes (896 identical in every field). Their `agent_s` (57.7 s) is with 24 episodes sharing
the GPUs. The submitted SQP (2026-12-13/14, commit 53a074e, `--configs '{"planner": "sqp", "noise":
0.3}'` with `--world-model checkpoints/wm.pt`; `data/logs/.official_sqp_run.sh`, 11.1 hours with one
worker on each GPU): reports in `data/eval_official_sqp/`, `mean_max_placed` 3.050, 2.987 and 3.057,
average 3.031, mean `agent_s` 79.1 s; against `eval_pipeline/fourier/sqp_noise0.3`, 897 of the 900
episodes are identical in every field and 899 reach the same `max_placed` (scene 100631, seed 0: 1
box here, 2 there).

Training (`train_cls.py`): the course's train split, validation on its val split; latents and
actions z-scored with the statistics in her `policy.pt`; predictor and optimizer as in
stable-worldmodel's `prejepa.yaml` (6 layers, 16 heads, 3 history frames, action embedding 10,
AdamW 5e-4, cosine schedule, 16-bit mixed precision, gradient clip 1); batch 128; at most 100
epochs, stopped after 5 epochs in which the validation loss fell by no more than 0.001;
`best.pt` is the epoch with the lowest validation loss. `dinowm_cls` stopped after 15 epochs
(110 minutes on one A6000) at validation loss 0.1749, still falling by about 0.0002 per epoch;
its 16-step rollout error is 0.364, against 1.089 for repeating the last frame.

## Baseline 2: patch-level DINO-WM with the course policy

```bash
./setup_env.sh                 # environment on /data3
SHARDS=40 ./fetch_convert.sh   # download, convert and delete the shards one at a time; re-running resumes
NAME=stack_dinowm EPOCHS=5 ./train.sh                      # first run, when the file held shards 0-7
NAME=stack_dinowm_full BATCH=128 EPOCHS=100 PATIENCE=5 MIN_DELTA=0.001 GPU=0,1 \
  INIT=$PWD/data/swm/checkpoints/stack_dinowm/weights_epoch_5.pt ./train.sh   # all 40 shards, two GPUs
NAME=stack_dinowm EPOCH=5 SEEDS="0" ./evaluate.sh          # course benchmark, 300 scenes per seed
```

Weights go to `data/swm/checkpoints/$NAME/` and reports next to them. The whole train split
(15,990 episodes, 5.9 M frames) takes about 34 GB: pixels are stored lossless, 32 consecutive
frames per compressed chunk.

- **Data**: train-split episodes of `bc-noise-4cube-20k`, shards 0-7 for `stack_dinowm` and all
  40 for `stack_dinowm_full`; the exact episode ids are in `dataset_meta.json` next to the weights.
- **Frames**: the tiled 128x256 frame squashed to 224x224, one row per rendered frame (2 Hz).
- **Actions**: the 125-D block of the 5 raw actions after each frame, so `frameskip=1`.
- **Inputs**: pixels and actions only. No proprio, because the course planner only sees frames.
- **Training**: stable-worldmodel defaults (DINOv2-S/14, 3 history frames, lr 5e-4).
  `stack_dinowm`: batch 32, 5 epochs. `stack_dinowm_full`: started from `stack_dinowm`, batch
  128 (64 on each of two GPUs), same early-stopping rule as above. It was stopped by hand on
  2026-11-27 during its third epoch, when baseline 1 replaced it; `weights_epoch_best.pt` is
  the second epoch (validation loss 0.1179). Its 34 GB training file was deleted the same day to
  free the disk, so resuming needs `SHARDS=40 ./fetch_convert.sh` again before the same `train.sh` command.
- **Evaluation**: course policy and subgoals, 16 candidates, tau 0.25; candidates are scored by
  the MSE between their final predicted DINO patch embedding and the subgoal's. Subgoal switching
  still uses the course encoder, so only the model that ranks candidates changes.

Result for `stack_dinowm` (sample seed 0, 300 validation scenes, final validation loss 0.141).
Our report is in `data/swm/checkpoints/stack_dinowm/weights_epoch_5-eval/`; the two reference
rows are the reports published with the course checkpoints.

| Model ranking the candidates | Mean boxes | >=1 | >=2 | >=3 | 4 |
|---|---|---|---|---|---|
| DINO-WM baseline 2 | 1.167 | 81.7% | 31.7% | 3.0% | 0.3% |
| Course world model | 1.440 | 85.7% | 44.3% | 11.3% | 2.7% |
| None (no planning) | 1.213 | 80.0% | 32.7% | 8.0% | 0.7% |

Paired over scenes, the baseline is 0.27 below the course planner (95% CI 0.14 to 0.41) and not
distinguishable from no planning (-0.05, CI -0.18 to +0.09).
