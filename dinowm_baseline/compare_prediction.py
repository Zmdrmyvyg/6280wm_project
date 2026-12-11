"""Open-loop prediction error of our DINO-WM and of the teammate's Fourier world model on the
same validation windows: mean squared error of the z-scored latent 1, 4 and 16 action blocks
ahead (0.5, 2 and 8 s), next to predicting no change (`hold`).

Both start from the same frame and get the same recorded actions. DINO-WM also sees the two
frames before it, as it does when planning; the Fourier model uses the current frame alone.
The difference comes with a 95% interval from resampling episodes. Run from the course
repository root:

  python -m dinowm_baseline.compare_prediction --latents data/dino_cls_her \
      --cache data/jepa-cache-4cube-20k --pipeline ../6280wm_project --dinowm data/ckpt/dinowm_cls/best.pt
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HORIZONS = (1, 4, 16)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--latents', type=Path, required=True, help='Folder with latents.f16')
    p.add_argument('--cache', type=Path, required=True, help='Folder with the course index.json and actions.f32')
    p.add_argument('--pipeline', type=Path, required=True, help='Checkout of 6280wm_project (policy.pt, wm.pt)')
    p.add_argument('--dinowm', type=Path, required=True, help='best.pt from dinowm_baseline.train_cls')
    p.add_argument('--split', default='val')
    p.add_argument('--stride', type=int, default=4, help='Use every N-th window of the split')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    sys.path.append(str(args.pipeline.resolve()))
    from dinowm_baseline.pipeline_agent import DinoWM, load_fourier
    from dinowm_baseline.train_cls import Latents

    data = Latents(args.latents, args.cache, args.pipeline/'checkpoints/policy.pt', args.device)
    dino = DinoWM(args.dinowm, args.device).model
    fourier = load_fourier(args.pipeline/'checkpoints/wm.pt', args.device)
    h = dino.history
    length = h+max(HORIZONS)  # h context frames (the last is "now"), then the frames to predict
    starts = data.windows(args.split, length)[::args.stride]
    errors = dict(dinowm=[], fourier=[], hold=[])
    for i in range(0, len(starts), 2048):
        ids = starts[i:i+2048]
        z, a = data.batch(ids, length)
        raw = data.a[ids[:, None]+torch.arange(h-1, length-1, device=ids.device)]  # blocks from now on, as recorded
        now, target = z[:, h-1], z[:, [h-1+k for k in HORIZONS]]
        rollout = dino.rollout(z[:, :h], a[:, :h-1], a[:, h-1:-1])
        predictions = dict(
            dinowm=rollout[:, [k-1 for k in HORIZONS]],
            fourier=torch.stack([fourier.terminal(now, raw[:, :k].reshape(len(ids), 5*k, 25)) for k in HORIZONS], 1),
            hold=now[:, None].expand_as(target))
        for name, prediction in predictions.items():
            errors[name].append((prediction-target).square().mean(-1).cpu())
    errors = {name: torch.cat(e).double().numpy() for name, e in errors.items()}  # (windows, horizons)

    first = np.sort([e['start'] for e in data.episodes])
    episode = np.unique(np.searchsorted(first, starts.cpu().numpy(), side='right'), return_inverse=True)[1]
    count = np.bincount(episode)
    gap = np.stack([np.bincount(episode, d) for d in (errors['dinowm']-errors['fourier']).T], 1)
    pick = np.random.default_rng(0).integers(0, len(count), (2000, len(count)))
    low, high = np.percentile(gap[pick].sum(1)/count[pick].sum(1)[:, None], [2.5, 97.5], 0)
    print(json.dumps(dict(
        split=args.split, windows=len(starts), episodes=len(count), blocks_ahead=HORIZONS,
        **{name: e.mean(0).round(4).tolist() for name, e in errors.items()},
        dinowm_minus_fourier=(errors['dinowm']-errors['fourier']).mean(0).round(4).tolist(),
        ci95_low=low.round(4).tolist(), ci95_high=high.round(4).tolist()), indent=2))


if __name__ == '__main__':
    main()
