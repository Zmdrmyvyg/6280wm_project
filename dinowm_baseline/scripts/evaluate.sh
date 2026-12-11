#!/usr/bin/env bash
# Run the course stacking benchmark (300 validation scenes) with the trained DINO-WM ranking
# the policy's candidates. Reports and a few rollout videos land next to the checkpoint, in
# data/swm/checkpoints/$NAME/weights_epoch_<EPOCH>-eval/.
#
#   NAME=stack_dinowm EPOCH=5 SEEDS="0 2 3" GPU=1 WORKERS=8 ./evaluate.sh
set -euo pipefail
P=$HOME/Projects/cis6280_dinowm_baseline
D=$P/data
CK=$D/swm/checkpoints/${NAME:-stack_dinowm}
export MUJOCO_GL=egl STABLEWM_HOME=$D/swm HF_HOME=$D/hf
cd "$P/cis6280-final-project"
exec "$D/venv/bin/python" -m dinowm_baseline.evaluate \
  --dino-ckpt "$CK/weights_epoch_${EPOCH:-5}.pt" --dataset-meta "$CK/dataset_meta.json" \
  "$D/ckpt/policy/policy.pt" --world-model "$D/ckpt/jepa/model.pt" \
  --kind goal --goals "$D/ckpt/goals/goals.npz" \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds ${SEEDS:-0} \
  --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
  --gpus "${GPU:-1}" --workers "${WORKERS:-8}" --videos 5
