# 6280wm_project

Selected CIS6280 dual-view stacking pipeline: **goal-conditioned Flow Matching
policy + frozen generic DINOv2-small + exploration-adapted Fourier WM + SQP+TVLQR**.
Original300scenes x policy seeds0/2/3=900episodes per controller.

| Controller | Mean peak boxes | Peak>=2 | Peak4 | Official release/hold success |
|---|---:|---:|---:|---:|
| Goal-conditioned FM only |2.317778|715/900|112/900|70/900|
| +Fourier+CEM |2.334444|732/900|112/900|61/900|
| +Fourier+SQP |2.353333|724/900|123/900|71/900|
| +Fourier+SQP+TVLQR |**2.370000**|723/900|134/900|72/900|

The paired planner-vs-new-policy confidence intervals include zero. Most gain over
oldFM1.586667 already appears in the new goal-conditioned policy. Peak4 differs
from official released/held success. This repository packages the audited version;
reorganization checks are not a repeated900case evaluation. See docs/RESULTS.md.

## Layout

```text
planner/       CEM,projected SQP,TVLQR feedback,analytic wrist derivatives
world_model/   Fourier recurrence,DINO encoder,count head,replay trainer,exploration source
policy/        goal adapter,FM transformer,sampler,agent,data and fine-tuning
configs/       policy.yaml,world_model.yaml,planner.yaml,evaluation.yaml,exploration.yaml
checkpoints/   SHA256 manifest;large model files are private release assets
scripts/       full benchmark runner,asset verification,asset download
third_party/   pinned official simulator and minimal MIT MultiImageObsEncoder utilities
results/       original complete metrics and coverage audits
provenance/    original manifests and exact historical training/collection sources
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
python -m scripts.verify_assets
python -m scripts.setup_simulator
```

Private checkpoint downloads require `gh auth login`,or manually download the
files from the private **best-2.370** release into checkpoints/. The selected
policy checkpoint is the exact EMA60000 bytes used for evaluation. No raw training
dataset or11GBlatent cache is included. DINO weights are already in encoder.pt;
no pretrained visual download occurs when loading the packaged inference encoder.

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

checkpoints/manifest.json binds every asset;provenance/original_manifest.json
retains the exact historical run hashes. Upstream attribution is in THIRD_PARTY.md.
This is a private course/research snapshot,not an official course baseline result.
