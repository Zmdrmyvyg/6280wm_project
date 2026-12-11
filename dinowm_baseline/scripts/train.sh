#!/usr/bin/env bash
# Train the stock stable-worldmodel DINO-WM (scripts/train/prejepa.py) on the converted shards.
# Only data settings differ from its default config: our HDF5 file, frameskip=1 (actions are
# already grouped per frame) and no proprio (the course planner only sees frames). The script
# runs through dinowm_baseline.train, which adds early stopping (stop after PATIENCE epochs in
# which the validation loss did not drop by more than MIN_DELTA), an optional warm start
# (INIT=<weights .pt>) and resuming. BATCH is the total batch size, split evenly over the GPUs
# listed in GPU.
# Weights land in data/swm/checkpoints/$NAME/, with the dataset's action statistics beside them.
# Re-running with the same NAME continues that run from data/swm/checkpoints/${NAME}_resume.ckpt;
# delete that file to start over.
#
#   NAME=stack_dinowm_full BATCH=128 EPOCHS=100 PATIENCE=5 MIN_DELTA=0.001 INIT=<weights .pt> GPU=0,1 ./train.sh
set -euo pipefail
P=$HOME/Projects/cis6280_dinowm_baseline
D=$P/data
NAME=${NAME:-stack_dinowm}
GPU=${GPU:-1}  # GPU 0 is shared with other users' servers
DEVICES=$(awk -F, '{print NF}' <<< "$GPU")
export STABLEWM_HOME=$D/swm HF_HOME=$D/hf SPT_CACHE_DIR=$D/runs CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$P/cis6280-final-project DINOWM_SCRIPT=$P/stable-worldmodel/scripts/train/prejepa.py
export DINOWM_PATIENCE=${PATIENCE:-5} DINOWM_MIN_DELTA=${MIN_DELTA:-0} DINOWM_INIT=${INIT:-}
export DINOWM_SAVE_STEPS=${SAVE_STEPS:-2000}
mkdir -p "$D/swm/checkpoints/$NAME"
cp "$D/swm/datasets/stack-train.json" "$D/swm/checkpoints/$NAME/dataset_meta.json"
cd "$D/runs"
exec "$D/venv/bin/python" -m dinowm_baseline.train \
  dataset_name="${DATA:-$D/swm/datasets/stack-train.h5}" frameskip=1 '~wm.encoding.proprio' \
  output_model_name="$NAME" trainer.devices="$DEVICES" batch_size=$(( ${BATCH:-32} / DEVICES )) \
  trainer.max_epochs="${EPOCHS:-5}" "$@"
