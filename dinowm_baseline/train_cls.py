"""Train a DINO-WM predictor on the teammate's latents (two DINOv2 CLS tokens per frame).

A frame's latent is the 768-D vector written by dinowm_baseline.encode_cls, z-scored with the
statistics stored in her policy checkpoint, so her policy, count head and planner can read the
predictions directly. The model is stable-worldmodel's DINO-WM with the two CLS tokens in place
of the 256 patch tokens: the same causal predictor, action embedding tiled onto every token,
teacher-forced next-frame MSE, optimizer and schedule as scripts/train/prejepa.py. One step is
one action block (5 controls, 0.5 s).

Trains on the course's train split and validates on its val split. Training stops when the
validation loss has not improved by --min-delta for --patience epochs; best.pt keeps the epoch
with the lowest validation loss. Run from the course repository root:

  python -m dinowm_baseline.train_cls --latents data/dino_cls --cache cache/jepa-cache-4cube-20k \
      --stats ../6280wm_project/checkpoints/policy.pt --out data/ckpt/dinowm_cls
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from stable_worldmodel.wm.prejepa.module import CausalPredictor, Embedder
import torch
from torch import nn
import torch.nn.functional as F

VIEWS, VIEW_DIM, ACTION_DIM = 2, 384, 125
PREDICTOR = dict(depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0)  # prejepa.yaml


class ClsDinoWM(nn.Module):
    def __init__(self, history=3, action_emb=10, **predictor):
        super().__init__()
        self.history = history
        self.action = Embedder(in_chans=ACTION_DIM, emb_dim=action_emb)
        self.predictor = CausalPredictor(num_patches=VIEWS, num_frames=history, dim=VIEW_DIM+action_emb, **predictor)

    def forward(self, z, actions):
        """z (B, T, 768) and the action block executed after each frame (B, T, 125), both
        normalized, T <= history. Returns (B, T, 768): entry t predicts the latent of frame t+1."""
        a = self.action(actions)[:, :, None].expand(-1, -1, VIEWS, -1)
        tokens = torch.cat([z.unflatten(-1, (VIEWS, VIEW_DIM)), a.to(z.dtype)], -1).flatten(1, 2)
        return self.predictor(tokens).unflatten(1, (-1, VIEWS))[..., :VIEW_DIM].flatten(-2)

    def rollout(self, z, past, future):
        """Open-loop prediction. z (B, C, 768): real context frames; past (B, C-1, 125): the blocks
        executed between them; future (B, H, 125): the blocks to imagine. Returns (B, H, 768)."""
        actions = torch.cat([past, future], 1)
        for _ in range(future.shape[1]):
            n = z.shape[1]
            lo = max(0, n-self.history)
            z = torch.cat([z, self(z[:, lo:], actions[:, lo:n])[:, -1:]], 1)
        return z[:, -future.shape[1]:]


class Latents:
    """All latents and action blocks on the GPU, normalized on access."""

    def __init__(self, latents, cache, stats, device):
        index = json.loads((cache/'index.json').read_text())
        info = torch.load(stats, map_location='cpu', weights_only=True)['info']
        self.stats = {k: torch.tensor(info[k], device=device) for k in ('z_mean', 'z_std', 'action_mean', 'action_std')}
        self.stats['action_std'].clamp_(min=.01)  # as in her world model
        n = index['frames']
        self.z = torch.from_numpy(np.fromfile(latents/'latents.f16', np.float16).reshape(n, VIEWS*VIEW_DIM)).to(device)
        self.a = torch.from_numpy(np.fromfile(cache/'actions.f32', np.float32).reshape(n, ACTION_DIM)).to(device)
        self.episodes, self.device = index['episodes'], device

    def windows(self, split, length):
        """First frame of every run of `length` consecutive frames inside one episode of the split."""
        return torch.cat([torch.arange(e['start'], e['start']+e['length']-length+1)
                          for e in self.episodes if e['split'] == split and e['length'] >= length]).to(self.device)

    def batch(self, starts, length):
        ids = starts[:, None]+torch.arange(length, device=self.device)
        s = self.stats
        return (self.z[ids].float()-s['z_mean'])/s['z_std'], (self.a[ids]-s['action_mean'])/s['action_std']


@torch.no_grad()
def validate(model, data, starts, anchors, horizon=16, batch=8192):
    """Teacher-forced loss on every val window, and open-loop error after 4 and 16 blocks."""
    model.eval()
    h = model.history
    total = 0.
    for i in range(0, len(starts), batch):
        z, a = data.batch(starts[i:i+batch], h+1)
        total += F.mse_loss(model(z[:, :-1], a[:, :-1]), z[:, 1:], reduction='sum').item()
    z, a = data.batch(anchors, h+horizon)
    pred, target = model.rollout(z[:, :h], a[:, :h-1], a[:, h-1:-1]), z[:, h:]
    out = dict(val_loss=total/(len(starts)*h*VIEWS*VIEW_DIM))
    for k in (4, horizon):
        out[f'rollout_h{k}'] = F.mse_loss(pred[:, k-1], target[:, k-1]).item()
        out[f'hold_h{k}'] = F.mse_loss(z[:, h-1], target[:, k-1]).item()  # predicting no change
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--latents', type=Path, required=True, help='Folder with latents.f16')
    p.add_argument('--cache', type=Path, required=True, help='Folder with the course index.json and actions.f32')
    p.add_argument('--stats', type=Path, required=True, help="Teammate's policy.pt (latent and action mean/std)")
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--history', type=int, default=3)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--min-delta', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    data = Latents(args.latents, args.cache, args.stats, args.device)
    h = args.history
    train, val = data.windows('train', h+1), data.windows('val', h+1)
    rng = np.random.default_rng(args.seed)
    anchors = torch.tensor([e['start']+int(rng.integers(e['length']-h-16+1)) for e in data.episodes
                            if e['split'] == 'val' and e['length'] >= h+16], device=args.device)
    config = dict(history=h, action_emb=10, **PREDICTOR)
    model = ClsDinoWM(**config).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.)
    per_epoch = len(train)//args.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: .5*(1+math.cos(math.pi*min(1., s/(args.epochs*per_epoch)))))
    scaler = torch.amp.GradScaler()
    print(json.dumps(dict(train_windows=len(train), val_windows=len(val), steps_per_epoch=per_epoch,
                          parameters=sum(q.numel() for q in model.parameters()))), flush=True)

    best, reference, bad = float('inf'), float('inf'), 0
    with open(args.out/'train-log.jsonl', 'a') as log:
        for epoch in range(1, args.epochs+1):
            model.train()
            t0, running = time.time(), 0.
            order = train[torch.randperm(len(train), device=args.device)]
            for i in range(per_epoch):
                z, a = data.batch(order[i*args.batch:(i+1)*args.batch], h+1)
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = F.mse_loss(model(z[:, :-1], a[:, :-1]).float(), z[:, 1:])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(opt)
                scaler.update()
                sched.step()
                running += loss.item() if i % 100 == 0 else 0.
            row = dict(epoch=epoch, train_loss=running/math.ceil(per_epoch/100), lr=sched.get_last_lr()[0],
                       minutes=round((time.time()-t0)/60, 2), **validate(model, data, val, anchors))
            if row['val_loss'] < best:
                best = row['val_loss']
                torch.save(dict(state_dict=model.state_dict(), config=config, epoch=epoch, validation=row,
                                stats={k: v.cpu() for k, v in data.stats.items()}), args.out/'best.pt')
            # Same rule as Lightning's EarlyStopping: only a drop of min_delta below the last
            # counted value resets the patience.
            if row['val_loss'] < reference-args.min_delta:
                reference, bad = row['val_loss'], 0
            else:
                bad += 1
            row.update(best=best, epochs_without_improvement=bad)
            log.write(json.dumps(row)+'\n')
            log.flush()
            print(json.dumps(row), flush=True)
            if bad >= args.patience:
                break
    print(json.dumps(dict(done=True, epochs=epoch, best_val_loss=best, early_stopped=bad >= args.patience)), flush=True)


if __name__ == '__main__':
    main()
