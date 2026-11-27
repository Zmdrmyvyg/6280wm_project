# Training and exploration

Policy and world-model training are separate. The selected policy did not train
on the added exploration failures. YAML files contain the exact selected recipe.

## Goal-conditioned FM
Prerequisites: full official cache/index.json+actions.f32, complete original frozen
DINO latent cache/latents.f16+latents.json, and original plain FM90k checkpoint
SHA256 66af702eb0c0541e571d40593695edc62d041f10383b1baf5386f61eb3e522dd.
That historical initialization is not the goal-conditioned checkpoint in this release.

```bash
python -m policy.train --cache /path/to/jepa-cache-4cube-20k \
  --latents /path/to/original-dino-latents \
  --warm-start /path/to/original-fm90k.pt --out runs/goal_fm
```

Uses all original eligible low-noise training anchors (sigma<=.04):9,650episodes,
3,238,277anchors;all401,348eligible validation anchors. Goal images are sampled
from the SAME source episode 1..16blocks ahead;never benchmark goals. Encoder
stays frozen. Full backbone and goal adapter train. Best selected EMA60000;
early stop70000,22.13epochs. Max100epochs. 

## Fourier replay fine-tuning
Prerequisites: complete original cache and latents; packed exploration arrays
train/val-{ctx,goal,native,target,counts}.npy, complete.json and provenance.json;
and ORIGINAL Fourier490k initialization. The selected local WM is the selected19k
adaptation,not its historical initialization. Full source is preserved in provenance.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m world_model.finetune --cache /path/to/cache --latents /path/to/latents \
  --packed /path/to/exploration/packed --initial-checkpoint /path/to/original-wm490k.pt \
  --out runs/wm_finetune
```

Global128=64original+64new,LR1e-5,plain16-endpoint normalized rollout MSE.
Frozen encoder,normalization,policy,count head. Validation guards original2s/8s
prediction MSE<=110%of initialization,selects best acquired8sMSE. Stopped24k,
selected19k. Full original replay pool is retained;max100acquisition epochs.

## Original exploration acquisition
world_model/exploration contains the exact historical source,including strict
original-workspace provenance checks. It requires the original STACK_ROOT layout,
old plain FM90k policy,original Fourier490k,original count head,recorded raw MuJoCo
states and a trained5-member local ensemble. It is an archival exact acquisition
entrypoint,not a newly rewritten collector. The portable policy/WM trainers above
consume the same cache/packed formats.

Selected4600nonbenchmark scenes (4000/400/200),4time-stratified restored states each.
At each state execute16actual8sbranches:8policy samples,4perturbed samples,
2planner proposals(CEM/SQP),2highest one-block ensemble-disagreement proposals
from32other policy candidates. Save clipped executed controls,all endpoints,
dual-view RGB and failures. Total train/val/test branches256000/25600/12800.
This data trains WM only. Replacing this collector's oldFM with the new goalFM
would create a different acquisition experiment.

The frozen_sources copies preserve original scripts/hashes. Portable import/path
changes are recorded in provenance/source_map.json;they are not a new900case run.

## Optional original warm-start stages
The selected runtime assets suffice for inference. To reconstruct the two
historical warm-start stages from the complete cached data:

```bash
python -m policy.train_base --cache /path/to/cache --latents /path/to/latents --out runs/plain_fm
python -m torch.distributed.run --standalone --nproc_per_node=8 -m world_model.pretrain \
  --cache /path/to/cache --latents /path/to/latents --run runs/fourier_pretrain
```

Base-stage settings are in policy.yaml/base_training and world_model.yaml/pretraining.
Multi-GPU/numerical-backend differences can change retrained checkpoint bytes;
verify task performance independently. The local export retains the original selected
bytes and original run evidence,not a promise of bitwise retraining reproduction.
