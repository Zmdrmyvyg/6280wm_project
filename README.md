# 6280wm_project

This branch evaluates a goal-conditioned flow-matching policy with a frozen DINOv2
encoder and an exploration-adapted Fourier world model. A full run covers the 300
course validation scenes with policy seeds 0, 2 and 3.

## Planner experiments

- [Report commands, model setup and timing definitions](docs/PLANNING.md)
- [Goal-policy versions](dinowm_baseline/transfer_planner.py) of Midpoint, Timed,
  CleanPrefix, Antithetic, Antithetic with feedback and Continuation. The
  [transfer runner](scripts/evaluate_transfer.py) writes to its own folder.
- [Frozen course planner catalog](course_planning/PLANNERS.md) and
  [historical scores](course_planning/REPORT.md) from the separate course models.

Run `python -m scripts.course_results` from this directory to recompute the
frozen-model tables with NumPy and no GPU. To evaluate a planner with **the
team's trained models** after setup, run

```bash
python -m scripts.evaluate --planner midpoint --num_candidate 32 --noise 0.3 --out runs/goal
```

For **the frozen course models**, change to `course_planning/` and follow its
[setup instructions](course_planning/README.md#setup). This directory has a
separate `scripts.evaluate` with the `--official` course JSON option.

## Layout

```text
planner/       CEM,projected SQP,TVLQR feedback,analytic wrist derivatives
world_model/   Fourier recurrence,DINO encoder,count head,replay trainer,exploration source
policy/        goal adapter,FM transformer,sampler,agent,data and fine-tuning
configs/       policy.yaml,world_model.yaml,planner.yaml,evaluation.yaml,exploration.yaml
checkpoints/   Original 19k manifest and 91k Fourier release hashes
scripts/       full benchmark runner,asset verification,asset download
third_party/   pinned official simulator and minimal MIT MultiImageObsEncoder utilities
provenance/    source mapping and exact historical training/collection sources
```

## Install

Python3.12,Linux and an appropriate CUDA/ROCm PyTorch2.10+torchvision0.25 build are
recommended for full evaluation. Install torch/torchvision for your GPU first;
this package does not replace a working cluster ROCm installation.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.download_checkpoints --repo Zmdrmyvyg/6280wm_project
python -m scripts.setup_simulator
```

Private checkpoint downloads require `gh auth login`, or manually download
`policy.pt` from the private **best-2.370** release into `checkpoints/`.
This is the selected goal-conditioned FM EMA60000 checkpoint.
The download helper fetches only the policy. See the [91k setup](docs/PLANNING.md#goal-policy-versions)
for the encoder, world model, count head and course goals. The six new planners
encode goal images at reset. Check their assets with `python -m scripts.evaluate_transfer`.

The four original commands below retain the packaged 19k checkpoint and
`goal_latents.pt` requirements, checked by `python -m scripts.verify_assets`.
For the paper's trained-model commands see the original
[goal-policy pipeline](dinowm_baseline/README.md#run).

## Evaluate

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

Inputs are128x256uint8tiled front/side RGB;each view has384DCLS,concatenated768D.
Policy uses3causal observations plus goal-current embedding and remaining time.
Execute5native25Dcontrols/replan0.5s;each subgoal lasts8s without distance gate.
Final target is retained with up-to8srolling prediction. One policy trajectory
anchors residual search;CEM does not resample16complete policy trajectories here.
Optimize15first-block wrist coordinates;22finger controls remain unchanged.
The2mm cumulative extra-command bound is not a physical displacement guarantee.

## Training and collection

See docs/TRAINING.md. Policy training uses original low-noise source demonstrations;
exploration branches improve the WM and are not blindly imitated by the policy.
Configs and code are separate. Changing YAML creates a different experiment.

## Checkpoint and source provenance

checkpoints/manifest.json records the expected runtime asset hashes.
Upstream attribution is in THIRD_PARTY.md.
This is a private course/research snapshot,not an official course baseline result.
