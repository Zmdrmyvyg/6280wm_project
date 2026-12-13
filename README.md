# 6280wm_project

Selected CIS6280 dual-view stacking pipeline: **goal-conditioned Flow Matching
policy + frozen generic DINOv2-small + exploration-adapted Fourier WM + SQP+TVLQR**.
Original300scenes x policy seeds0/2/3=900episodes per controller.

## Layout

```text
planner/       CEM,projected SQP,TVLQR feedback,analytic wrist derivatives
world_model/   Fourier recurrence,DINO encoder,count head,replay trainer,exploration source
policy/        goal adapter,FM transformer,sampler,agent,data and fine-tuning
configs/       policy.yaml,world_model.yaml,planner.yaml,evaluation.yaml,exploration.yaml
checkpoints/   SHA256 manifest;only the selected policy checkpoint is a release asset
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
Only this policy weight is published. WM, encoder, count-head weights, goals and
latent caches must be supplied separately at the paths in `configs/` before
running inference. The asset manifest records their expected checksums.
Raw datasets and evaluation results are not published.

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

### Submitted configuration, with the course's evaluate.py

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

The goal policy alone at noise 0.3, at a4e5bbe (2026-12-13; reports in `results/official/`):
`mean_max_placed` 3.003, 3.017 and 3.053 for sample seeds 0, 2 and 3, average **3.024**
(baselines 1.27 and 1.41). Alone on one RTX A6000 it takes 13.0 s per episode, 0.41 times the
course planner's 31.9 s on the same GPU; the reports' `agent_s` (57.7 s) was measured with 24
episodes sharing two GPUs. How the noise was chosen, and what else was tried:
`dinowm_baseline/README.md`.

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
