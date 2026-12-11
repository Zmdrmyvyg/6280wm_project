#!/usr/bin/env bash
# Fetch the course checkpoints, then the first SHARDS demonstration shards one at a time:
# download a shard, append it to the stable-worldmodel HDF5 files, delete the tar.
# Safe to re-run; finished shards are skipped and partial downloads resume.
#
#   SHARDS=8 ./fetch_convert.sh
set -uo pipefail
P=$HOME/Projects/cis6280_dinowm_baseline
D=$P/data
MODELS=https://huggingface.co/YongYong/cis6280-stack-world-models-v2/resolve/main
DATA=https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2/resolve/main
fetch() { python3 "$P/tools/fetch.py" "$1" "$2" || { echo "FETCH_FAILED $2"; exit 1; }; }

fetch $MODELS/jepa/smwm-c3/model.pt $D/ckpt/jepa/model.pt
fetch $MODELS/policy/df-smwm-c1-sigma04/policy.pt $D/ckpt/policy/policy.pt
fetch $DATA/goals/scripted-val300-every80/goals.npz $D/ckpt/goals/goals.npz
fetch $DATA/bc-noise-4cube-20k/manifest.json $D/raw/manifest.json

for i in $(seq 0 $((${SHARDS:-8}-1))); do
  n=$(printf %05d "$i")
  tar=$D/raw/episodes-$n-of-00040.tar
  [ -e "$D/raw/converted-$n" ] && continue
  fetch $DATA/bc-noise-4cube-20k/episodes-$n-of-00040.tar "$tar"
  until grep -q INSTALL_DONE "$D/logs/install.log" 2>/dev/null; do sleep 30; done
  (cd "$P/cis6280-final-project" && "$D/venv/bin/python" -m dinowm_baseline.convert \
     --data "$D/raw" --out "$D/swm/datasets" --workers 32) || { echo "CONVERT_FAILED $n"; exit 1; }
  rm "$tar"
  touch "$D/raw/converted-$n"
  echo "SHARD_DONE $n $(date +%H:%M:%S) $(df -h /data3 | tail -1 | awk '{print $4}') free"
done
echo ALL_SHARDS_DONE
