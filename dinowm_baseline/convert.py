"""Convert the course demonstration shards into stable-worldmodel HDF5 datasets for DINO-WM.

Each row is one rendered frame (2 Hz): `pixels` is the tiled front|side frame resized to a
square, `action` the 125-D block of the 5 raw actions executed after it (zeros on an episode's
last frame, which is never a predictor input) and `proprio` the 75-D proprioception at that
frame. Actions are already grouped per frame, so train stable-worldmodel with frameskip=1.

Shards are read in place (no untarring). Each split goes to <name>-<split>.h5, with a
<name>-<split>.json next to it holding the frame geometry, the converted episode ids and the
action mean/std that stable-worldmodel's z-score normalizer derives from the file. The
planning agent needs that .json. Re-running appends the episodes that are not in the files
yet, so shards can be downloaded, converted and deleted one at a time.

Run from the course repository root:

  python -m dinowm_baseline.convert --data dataset/bc-noise-4cube-20k --out /data/swm/datasets
"""
import argparse
import io
import json
from multiprocessing import Pool
import os
from pathlib import Path
import tarfile
import time

import numpy as np

from dinowm_baseline.frames import LAYOUTS, to_square

STRIDE = 5
ACTION_DIM = STRIDE*25
PROPRIO_DIM = 75
COLUMNS = ('pixels', 'action', 'proprio')
# Consecutive frames are ~97% identical, so compressing 32 of them as one chunk stores the
# pixel column about 6x smaller than frame by frame, still lossless.
PIXEL_CHUNK = 32


def index_shard(path):
    """(episode_id, byte offset, size) of every observations.npz in one tar shard."""
    found = []
    with tarfile.open(path) as tar:
        for member in tar:
            if member.isfile() and member.name.endswith('/observations.npz'):
                found.append((Path(member.name).parent.name, member.offset_data, member.size))
    return str(path), found


def load_episode(job):
    path, offset, size, image_size, layout = job
    with open(path, 'rb') as f:
        f.seek(offset)
        blob = f.read(size)
    with np.load(io.BytesIO(blob)) as d:
        rgb, raw, proprio = d['rgb'], d['actions'], d['proprio']
        steps = d['rgb_steps'] if 'rgb_steps' in d.files else np.arange(len(rgb))
    keep = steps % STRIDE == 0
    count = len(raw)//STRIDE+1
    if not np.array_equal(steps[keep], np.arange(count)*STRIDE):
        raise ValueError(f'unexpected RGB steps in {path} at byte {offset}')
    tiled = np.concatenate(list(rgb[keep].transpose(1, 0, 2, 3, 4)), axis=2)
    pixels = np.stack([to_square(frame, image_size, layout) for frame in tiled])
    action = np.zeros((count, ACTION_DIM), np.float32)
    action[:count-1] = raw[:(count-1)*STRIDE].reshape(count-1, ACTION_DIM)
    return pixels, action, proprio[::STRIDE][:count].astype(np.float32)


def append_split(pool, out, ids, located, args):
    import h5py
    import hdf5plugin
    side = out.with_suffix('.json')
    meta = json.loads(side.read_text()) if side.exists() else None
    if meta and (meta['image_size'], meta['layout']) != (args.image_size, args.layout):
        raise SystemExit(f'{out} was written with image_size={meta["image_size"]} layout={meta["layout"]}')
    episodes = list(meta['episode_ids']) if meta else []
    ids = sorted(set(ids)-set(episodes))
    if not ids:
        return meta
    jobs = [(*located[i], args.image_size, args.layout) for i in ids]
    s, t0 = args.image_size, time.time()
    total = np.asarray(meta['action_sum']) if meta else np.zeros(ACTION_DIM)
    square = np.asarray(meta['action_sumsq']) if meta else np.zeros(ACTION_DIM)
    # libver='latest' because stable-worldmodel opens the file in SWMR read mode.
    # The chunk cache holds the trailing partial pixel chunk, so it is compressed once.
    with h5py.File(out, 'a' if meta else 'w', libver='latest', rdcc_nbytes=64 << 20) as f:
        if meta is None:
            f.create_dataset('pixels', shape=(0, s, s, 3), maxshape=(None, s, s, 3), dtype=np.uint8,
                             chunks=(PIXEL_CHUNK, s, s, 3), **hdf5plugin.Zstd(clevel=args.clevel))
            for key, dim in (('action', ACTION_DIM), ('proprio', PROPRIO_DIM)):
                f.create_dataset(key, shape=(0, dim), maxshape=(None, dim), dtype=np.float32, chunks=(4096, dim))
            f.create_dataset('ep_len', shape=(0,), maxshape=(None,), dtype=np.int32)
            f.create_dataset('ep_offset', shape=(0,), maxshape=(None,), dtype=np.int64)
        # The .json is written last, so it is the record of what is complete: drop anything an
        # interrupted run left in the file beyond it.
        lengths = f['ep_len'][:len(episodes)].tolist()
        rows = int(sum(lengths))
        for key in COLUMNS:
            f[key].resize(rows, axis=0)
        # Results are large (tens of MB per episode), so episodes are requested in bounded
        # batches: an unbounded imap would buffer them faster than this process can write.
        batch = 2*args.workers
        for first in range(0, len(jobs), batch):
            for p, a, q in pool.imap(load_episode, jobs[first:first+batch]):
                n = len(p)
                for key, value in zip(COLUMNS, (p, a, q)):
                    f[key].resize(rows+n, axis=0)
                    f[key][rows:rows+n] = value
                lengths.append(n)
                rows += n
                total = total+a.sum(0, dtype=np.float64)
                square = square+np.square(a, dtype=np.float64).sum(0)
            print(json.dumps(dict(file=out.name, new_episodes=min(first+batch, len(jobs)), of=len(jobs), frames=rows,
                                  minutes=round((time.time()-t0)/60, 1))), flush=True)
        for key, values in (('ep_len', lengths), ('ep_offset', np.cumsum([0]+lengths[:-1]))):
            f[key].resize(len(lengths), axis=0)
            f[key][:] = values
    # Same statistics as stable_worldmodel.data.ZScoreScaler.fit on the whole action column.
    mean = total/rows
    std = np.sqrt(np.maximum(square/rows-mean**2, 0.))
    meta = dict(source=str(args.data), episodes=len(lengths), frames=rows, image_size=s, layout=args.layout,
                stride=STRIDE, bytes=out.stat().st_size, action_mean=mean.tolist(), action_std=std.tolist(),
                action_sum=total.tolist(), action_sumsq=square.tolist(), episode_ids=episodes+ids)
    temp = side.with_suffix('.json.tmp')
    temp.write_text(json.dumps(meta))
    os.replace(temp, side)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Folder with manifest.json and episodes-*.tar')
    p.add_argument('--out', type=Path, required=True, help='Output folder')
    p.add_argument('--name', default='stack')
    p.add_argument('--splits', nargs='+', default=['train'])
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--layout', choices=LAYOUTS, default='squash')
    p.add_argument('--clevel', type=int, default=9, help='Zstandard level for the pixel column')
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    manifest = json.loads((args.data/'manifest.json').read_text())
    split = {e['episode_id']: e['split'] for e in manifest['episodes'] if e.get('execution_status', 'ok') == 'ok'}
    shards = sorted(args.data.glob('episodes-*.tar'))
    if not shards:
        raise SystemExit(f'no episodes-*.tar in {args.data}')
    args.out.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        located = {}
        for path, found in pool.imap_unordered(index_shard, shards):
            for episode, offset, size in found:
                located[episode] = (path, offset, size)
        print(json.dumps(dict(shards=len(shards), episodes_found=len(located), in_manifest=len(split))), flush=True)
        for name in args.splits:
            ids = [e for e in located if split.get(e) == name]
            meta = append_split(pool, args.out/f'{args.name}-{name}.h5', ids, located, args)
            if meta:
                print(json.dumps(dict(split=name, episodes=meta['episodes'], frames=meta['frames'],
                                      gigabytes=round(meta['bytes']/1e9, 2),
                                      kilobytes_per_frame=round(meta['bytes']/meta['frames']/1e3, 1))), flush=True)


if __name__ == '__main__':
    main()
