"""Encode the demonstration frames the way the teammate's pipeline (6280wm_project) does.

Each frame's front and side views go separately through frozen DINOv2-small at 224 px; the two
CLS tokens are concatenated into one 768-D latent. Her own encoder module does the work, loaded
with the public facebook/dinov2-small weights.

Output, row-aligned with the course's derived/jepa-cache-4cube-20k (index.json, actions.f32):

  latents.f16  (frames, 768) float16
  counts.u8    (frames,) boxes stacked at that frame, as the benchmark counts them
               (the largest tower in the goal zone); 255 = frame not encoded yet

One shard per call, so shards can be downloaded, encoded and deleted one at a time. Episodes
that are already encoded are skipped. Run from the course repository root:

  python -m dinowm_baseline.encode_cls --shard episodes-00000-of-00040.tar \
      --cache cache/jepa-cache-4cube-20k --out data/dino_cls --pipeline ../6280wm_project
"""
import argparse
import io
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import torch

from assignment.training.data.signals import at, tower

STRIDE = 5
DIM = 768
FILES = ('observations.npz', 'privileged.npz', 'metadata.json')


def index_shard(path):
    """episode id -> {file name: (byte offset, size)} for the episode files in one tar shard."""
    found = {}
    with tarfile.open(path) as tar:
        for member in tar:
            name = Path(member.name)
            if member.isfile() and name.name in FILES:
                found.setdefault(name.parent.name, {})[name.name] = (member.offset_data, member.size)
    return found


def load_episode(job):
    path, episode, spans = job

    def read(name):
        with open(path, 'rb') as f:
            f.seek(spans[name][0])
            return f.read(spans[name][1])

    with np.load(io.BytesIO(read('observations.npz'))) as d:
        rgb, goal, transitions = d['rgb'], d['goal_xy'], len(d['actions'])
        steps = d['rgb_steps'] if 'rgb_steps' in d.files else np.arange(len(rgb))
    keep = steps % STRIDE == 0
    count = transitions//STRIDE+1
    if not np.array_equal(steps[keep], np.arange(count)*STRIDE):
        raise ValueError(f'unexpected RGB steps in {episode}')
    tiled = np.concatenate(list(rgb[keep].transpose(1, 0, 2, 3, 4)), axis=2)  # front | side
    half = json.loads(read('metadata.json'))['scene']['goal_half_width']
    with np.load(io.BytesIO(read('privileged.npz'))) as d:
        truth = {k: d[k] for k in d.files if k.startswith('object_')}
    counts = [tower(at(truth, t), goal, half)[0].sum() for t in range(0, count*STRIDE, STRIDE)]
    return episode, tiled, np.asarray(counts, np.uint8)


def build_encoder(pipeline, device):
    sys.path.insert(0, str(pipeline))
    from transformers import Dinov2Model
    from world_model.encoder import FrozenDinoMultiImageFeatures
    encoder = FrozenDinoMultiImageFeatures()
    weights = Dinov2Model.from_pretrained('facebook/dinov2-small').state_dict()
    encoder.obs_encoder.key_model_map['rgb'].encoder.load_state_dict(weights)
    return encoder.to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--shard', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True, help='Folder with the course index.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pipeline', type=Path, required=True, help='Checkout of 6280wm_project')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch', type=int, default=256, help='Frames (two views each) per encoder call')
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()

    index = json.loads((args.cache/'index.json').read_text())
    where = {e['episode_id']: (e['start'], e['length']) for e in index['episodes']}
    args.out.mkdir(parents=True, exist_ok=True)
    new = not (args.out/'counts.u8').exists()
    mode = 'w+' if new else 'r+'
    latents = np.memmap(args.out/'latents.f16', np.float16, mode, shape=(index['frames'], DIM))
    counts = np.memmap(args.out/'counts.u8', np.uint8, mode, shape=(index['frames'],))
    if new:
        counts[:] = 255

    spans = index_shard(args.shard)
    jobs = [(str(args.shard), e, s) for e, s in spans.items() if e in where and counts[where[e][0]] == 255]
    t0, frames, batch = time.time(), 0, 2*args.workers
    with Pool(args.workers) as pool, torch.no_grad():  # workers fork before CUDA starts
        encoder = build_encoder(args.pipeline, args.device)
        for first in range(0, len(jobs), batch):
            for episode, tiled, c in pool.imap(load_episode, jobs[first:first+batch]):
                start, length = where[episode]
                if len(tiled) != length:
                    raise ValueError(f'{episode}: {len(tiled)} frames, index.json says {length}')
                x = torch.from_numpy(tiled)
                z = torch.cat([encoder(x[i:i+args.batch].to(args.device)) for i in range(0, length, args.batch)])
                latents[start:start+length] = z.float().cpu().numpy()
                counts[start:start+length] = c
                frames += length
    latents.flush()
    counts.flush()
    seconds = time.time()-t0
    print(json.dumps(dict(shard=args.shard.name, episodes_in_shard=len(spans), encoded=len(jobs), frames=frames,
                          minutes=round(seconds/60, 1), frames_per_s=round(frames/max(seconds, 1e-9)),
                          total_done=int((counts != 255).sum()), of=index['frames'])), flush=True)


if __name__ == '__main__':
    main()
