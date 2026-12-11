#!/usr/bin/env bash
# Build the latent cache for the teammate's pipeline: fetch the 40 demonstration shards, encode
# every frame into her 768-D DINOv2 CLS latent (dinowm_baseline.encode_cls), delete each shard.
# The next shard downloads while the current one is encoded, so two are on disk at a time.
# Also fetches the course's action cache that the latents are row-aligned with.
# Safe to re-run; finished shards are skipped and partial downloads resume.
#
#   GPU=1 ./fetch_encode.sh
set -uo pipefail
P=$HOME/Projects/cis6280_dinowm_baseline
D=$P/data
CACHE=$D/jepa-cache-4cube-20k
RAW=$P/cache/raw  # home disk: /data3 has no room for shards in transit next to the latents
DATA=https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2/resolve/main
export CUDA_VISIBLE_DEVICES=${GPU:-1} HF_HOME=$D/hf
fetch() { python3 "$P/tools/fetch.py" "$1" "$2"; }
shard() { printf 'episodes-%05d-of-00040.tar' "$1"; }
marker() { printf '%s/dino_cls/encoded-%05d' "$D" "$1"; }
download() { fetch "$DATA/bc-noise-4cube-20k/$(shard "$1")" "$RAW/$(shard "$1")"; }

mkdir -p "$RAW" "$D/dino_cls"
fetch $DATA/derived/jepa-cache-4cube-20k/index.json "$CACHE/index.json" || { echo "FETCH_FAILED index.json"; exit 1; }
fetch $DATA/derived/jepa-cache-4cube-20k/actions.f32 "$CACHE/actions.f32" || { echo "FETCH_FAILED actions.f32"; exit 1; }

todo=()
for i in $(seq 0 39); do [ -e "$(marker "$i")" ] || todo+=("$i"); done
[ ${#todo[@]} -gt 0 ] && { download "${todo[0]}" & pid=$!; }
for k in "${!todo[@]}"; do
  i=${todo[$k]}
  wait "$pid" || { echo "FETCH_FAILED $(shard "$i")"; exit 1; }
  next=${todo[$((k+1))]:-}
  [ -n "$next" ] && { download "$next" & pid=$!; }
  (cd "$P/cis6280-final-project" && "$D/venv/bin/python" -m dinowm_baseline.encode_cls --shard "$RAW/$(shard "$i")" \
     --cache "$CACHE" --out "$D/dino_cls" --pipeline "$P/6280wm_project" --workers 32) \
     || { echo "ENCODE_FAILED $(shard "$i")"; exit 1; }
  rm "$RAW/$(shard "$i")"
  touch "$(marker "$i")"
  echo "SHARD_DONE $i $(date +%H:%M:%S) free: home $(df -h / | tail -1 | awk '{print $4}'), data3 $(df -h /data3 | tail -1 | awk '{print $4}')"
done
echo ALL_SHARDS_DONE
