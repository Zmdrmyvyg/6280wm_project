#!/usr/bin/env bash
# Build the project environment on /data3 (the root disk is nearly full). Safe to re-run:
# uv keeps finished downloads in its cache, so each attempt only fetches what is missing.
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH
P=$HOME/Projects/cis6280_dinowm_baseline
D=$P/data
export UV_CACHE_DIR=$D/uv-cache UV_HTTP_TIMEOUT=900 UV_HTTP_RETRIES=8 UV_CONCURRENT_DOWNLOADS=3
[ -x $D/venv/bin/python ] || uv venv -q --python 3.11 $D/venv
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  echo "attempt $attempt $(date +%H:%M:%S)"
  if uv pip install --python $D/venv/bin/python -e "$P/stable-worldmodel[train]" h5py hdf5plugin \
       "mujoco>=3.3,<4" "gymnasium>=1.1,<2" "numpy>=2" "imageio[ffmpeg]>=2.30" "pillow>=10" "scipy>=1.14" \
       "torch>=2.6,<3" "huggingface_hub>=0.26" "matplotlib>=3.9,<4" \
     && uv pip install --python $D/venv/bin/python -e $P/cis6280-final-project --no-deps; then
    $D/venv/bin/python -c "import torch, mujoco, h5py, hdf5plugin, transformers, lightning, stable_pretraining, stable_worldmodel; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.device_count())" \
      && { echo INSTALL_DONE; exit 0; }
  fi
  sleep 20
done
echo INSTALL_FAILED
exit 1
