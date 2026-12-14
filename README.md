# 6280wm_project

CIS 6280 final project, Team 14 (Training track): stacking four boxes with a dexterous hand from
two camera views. A frozen pretrained DINOv2-small encoder, a goal-conditioned flow-matching
policy, Fourier latent dynamics as the world model, and planners (CEM, SQP, SQP+TVLQR) that edit
the wrist commands in the first block of the policy's plan. **Submitted configuration: SQP on the
Fourier world model, with the policy sampled at noise 0.3** ([below](#submitted-configuration-with-the-courses-evaluatepy)).
Every evaluation runs the course's 300 validation scenes x policy seeds 0/2/3 = 900 episodes.
The [planner experiments](#planner-experiments) compare sampling planners, also with the course's
frozen models.

## Layout

```text
planner/       CEM,projected SQP,TVLQR feedback,analytic wrist derivatives
world_model/   Fourier recurrence,DINO encoder,count head,replay trainer,exploration source
policy/        goal adapter,FM transformer,sampler,agent,data and fine-tuning
configs/       policy.yaml,world_model.yaml,planner.yaml,evaluation.yaml,exploration.yaml
checkpoints/   original 19k manifest and 91k Fourier release hashes;the weights are release assets (see Install)
scripts/       evaluate_official (the course's evaluate.py),benchmark runner,asset verification
third_party/   pinned official simulator and minimal MIT MultiImageObsEncoder utilities
provenance/    source mapping and exact historical training/collection sources
results/       the course's JSON reports of the submitted configuration and the policy alone
dinowm_baseline/  DINO-WM baseline,the report's evaluation pipeline,experiments,figures,planner ports
course_planning/  planners on the course's frozen models,their presets and archived results
docs/          TRAINING.md,PLANNING.md (planner experiments: commands,model setup,timing)
```

## Install

Python3.12,Linux and an appropriate CUDA/ROCm PyTorch2.10+torchvision0.25 build are
recommended for full evaluation. Install torch/torchvision for your GPU first;
this package does not replace a working cluster ROCm installation.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.setup_simulator
# the weights: two releases of this repository (gh auth login)
gh release download best-2.370 --repo Zmdrmyvyg/6280wm_project --dir checkpoints \
    --pattern policy.pt --pattern count.pt
gh release download dino-fourier-dualview-91k --repo Zmdrmyvyg/6280wm_project --dir checkpoints \
    --pattern wm.pt --pattern encoder.pt
# the goal images of the 300 validation scenes, from the course's dataset
hf download YongYong/cis6280-stack-datasets-v2 goals/scripted-val300-every80/goals.npz \
    --repo-type dataset --local-dir dataset
cp dataset/goals/scripted-val300-every80/goals.npz checkpoints/goals.npz
```

`policy.pt` is the selected goal-conditioned policy (EMA weights at step 60,000) and `count.pt`
its box-count head; `wm.pt` is the Fourier world model at step 91,000 and `encoder.pt` the
DINOv2-small encoder (public weights, frozen). `scripts.evaluate_official` checks each of them
against its SHA-256 before it runs; `python -m scripts.evaluate_transfer` checks them for the
planner experiments. `goals.npz` is the course's file unchanged (SHA-256
`806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965`). Raw datasets and latent
caches are not published.

## Submitted configuration, with the course's evaluate.py

SQP on the Fourier world model around the goal policy, every policy sample started from
Gaussian noise of standard deviation 0.3 instead of 1 (`planner.controller.Agent(variant='sqp',
noise=0.3)`; nothing retrained). The world model is `checkpoints/wm.pt` of release
`dino-fourier-dualview-91k` (the manifest's `wm.pt` adapted further, to step 91,000; SHA-256
`1f50e3c62948f44e2ed5259d7a947cd542a9f764002b05d9e5efd826f37229ac`); the goal frames are
encoded when an episode starts. `scripts.evaluate_official` runs the course's Stage 5
`evaluate.py` with only the agent construction replaced and writes the course's JSON report
for each sample seed:

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m scripts.evaluate_official checkpoints/policy.pt --world-model checkpoints/wm.pt --kind goal \
    --goals checkpoints/goals.npz --scenes 300 --sample-seeds 0 2 3 \
    --configs '{"planner": "sqp", "noise": 0.3}' --gpus 0 --workers 1 --out-dir runs/official
```

One worker per GPU (`--gpus 0,1 --workers 2` for two): one SQP episode keeps a GPU busy, and
the reports' `agent_s` grows with every other worker sharing it. For other scenes, take the
course's command, run `python -m scripts.evaluate_official` in place of `python -m
assignment.training.planning.evaluate` with `checkpoints/policy.pt`, `--world-model
checkpoints/wm.pt`, `--kind goal` and `--configs '{"planner": "sqp", "noise": 0.3}'`; every
other argument is passed on unchanged. Without `--world-model` and with `--configs '{"noise":
0.3}'` it runs the goal policy alone.

The submitted configuration, run with this command at 53a074e (2026-12-13, the same agent code as
this commit; reports in `results/official/`): `mean_max_placed` 3.050, 2.987 and 3.057 for sample
seeds 0, 2 and 3, average **3.031** (baselines 1.27 and 1.41), success 27.1%. The reports' mean
`agent_s` is 79.1 s per episode with one episode per GPU (RTX A6000, `--gpus 0,1 --workers 2`), 2.48
times the course planner's 31.9 s on the same GPU (the limit is 3). 897 of the 900 episodes are
identical in every field to the run of `dinowm_baseline/evaluate_pipeline.py` behind our report's other
numbers, and 899 reach the same `max_placed` (floating-point differences on the GPU).

The goal policy alone at noise 0.3, at a4e5bbe (2026-12-13; reports in `results/official/`):
`mean_max_placed` 3.003, 3.017 and 3.053 for sample seeds 0, 2 and 3, average **3.024**
(baselines 1.27 and 1.41). Alone on one RTX A6000 it takes 14.9 s for a full episode, 0.47 times
the course planner's 31.9 s on the same GPU; the reports' `agent_s` (57.7 s) was measured with 24
episodes sharing two GPUs. How the noise was chosen, and what else was tried:
`dinowm_baseline/README.md`.

Inputs are128x256uint8tiled front/side RGB;each view has384DCLS,concatenated768D.
Policy uses3causal observations plus goal-current embedding and remaining time.
Execute5native25Dcontrols/replan0.5s;each subgoal lasts8s without distance gate.
Final target is retained with up-to8srolling prediction. One policy trajectory
anchors residual search;CEM does not resample16complete policy trajectories here.
Optimize15first-block wrist coordinates;22finger controls remain unchanged.
The2mm cumulative extra-command bound is not a physical displacement guarantee.

## Planner experiments

- [Report commands, model setup and timing definitions](docs/PLANNING.md)
- [Goal-policy versions](dinowm_baseline/transfer_planner.py) of Midpoint, Timed,
  CleanPrefix, Antithetic, Antithetic with feedback and Continuation. The
  [transfer runner](scripts/evaluate_transfer.py) writes to its own folder.
- [Frozen course planner catalog](course_planning/PLANNERS.md) and
  [historical scores](course_planning/REPORT.md) from the separate course models.

Run `python -m scripts.course_results` from this directory to recompute the
frozen-model tables with NumPy and no GPU. To evaluate a planner with **the
team's trained models** after the Install steps, run

```bash
python -m scripts.evaluate --planner midpoint --num_candidate 32 --noise 0.3 --out runs/goal
```

For **the frozen course models**, change to `course_planning/` and follow its
[setup instructions](course_planning/README.md#setup). This directory has a
separate `scripts.evaluate` with the `--official` course JSON option.

## Other planners, with the repository's runner

```bash
export MUJOCO_GL=osmesa       # or egl if configured on your Linux server
export PYOPENGL_PLATFORM=osmesa
python -m scripts.evaluate --planner sqp_tvlqr --out runs/eval
python -m scripts.evaluate --planner policy_only --out runs/eval
python -m scripts.evaluate --planner cem --out runs/eval
python -m scripts.evaluate --planner sqp --out runs/eval
```

Each command defaults to ALL900cases and resumes completed per-case files.
For independent allocated workers,use identical --shards N and different
--shard-index 0..N-1 with a shared output directory. No worker should share an
index. The official task/evaluation loop is vendored unchanged at the pinned
course commit;original goals and seeds are preserved.

These four commands first check every asset of `checkpoints/manifest.json`
(`python -m scripts.verify_assets`), which lists the world model before its last adaptation (step
19k) and a `goal_latents.pt` cache that is not published, so they do not run with the files of the
Install section; the six planners of the planner experiments do. The planner, noise and policy
comparisons of our report were run with `dinowm_baseline/evaluate_pipeline.py` (see
[`dinowm_baseline/README.md`](dinowm_baseline/README.md#run)).

## Training and collection

See docs/TRAINING.md. Policy training uses original low-noise source demonstrations;
exploration branches improve the WM and are not blindly imitated by the policy.
Configs and code are separate. Changing YAML creates a different experiment.

## Checkpoint and source provenance

checkpoints/manifest.json records the expected runtime asset hashes.
Upstream attribution is in THIRD_PARTY.md.
This is a private course/research snapshot,not an official course baseline result.
