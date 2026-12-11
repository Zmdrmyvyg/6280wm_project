"""Fine-tune her goal policy on its own successful attempts (filtered self-imitation), mixed
with the course demonstrations it was trained on.

From the rollouts of collect_rollouts.py it keeps, for every box that was stacked and is in the
tower again 3 to 8 s later (a touch of the hand takes it out of the count for a moment), the
decisions from LEAD decisions before that box was last picked up until it was placed (segments
of the third and fourth box count twice). Each batch
draws --own of its windows from these segments and the rest from her demonstration windows
(policy.data.GoalData: train split, sigma <= 0.04); goals are frames 1 to 16 blocks ahead in the
same episode, as in her training. Starts from her checkpoints/policy.pt (or --init, for a second
round) and saves the EMA weights in its format. From the course repository root:

  python -m dinowm_baseline.finetune_policy --pipeline ../6280wm_project \
      --cache data/jepa-cache-4cube-20k --latents data/dino_cls_her \
      --rollouts data/selfimprove/rollouts --out data/ckpt/goal_si
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np

LEAD = 12   # decisions kept before the final pick-up (6 s: the reach and the grasp)
HOLD = (30, 80)  # control steps after the placement in which the box has to be in the tower


def segments(path):
    """One rollout's (first, last, box) decision ranges as described above, and its arrays."""
    t = np.load(path)
    count, held = t['count'], t['held'].any(1)
    spans, previous = [], 0
    for k, step in enumerate(json.loads(str(t['row']))['stage_steps'], 1):
        s = step-1  # control step at which the tower first held k boxes
        if s+HOLD[0] >= len(count) or (count[s+HOLD[0]:s+HOLD[1]] >= k).any():
            lifts = np.flatnonzero(held[1:s+1] & ~held[:s])+1
            if len(lifts):
                spans.append((max(previous, lifts[-1]//5-LEAD), s//5, k))
        previous = s//5+1
    return spans, t['z'], t['actions']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pipeline', type=Path, required=True, help='Checkout of 6280wm_project')
    p.add_argument('--cache', type=Path, required=True, help='Folder with the course index.json and actions.f32')
    p.add_argument('--latents', type=Path, required=True, help='Folder with latents.f16')
    p.add_argument('--rollouts', type=Path, nargs='+', required=True, help='Folders from collect_rollouts')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--init', type=Path, help='Checkpoint to start from (default her checkpoints/policy.pt)')
    p.add_argument('--own', type=float, default=.3, help='Share of each batch from the own segments')
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--save-every', type=int, default=2000)
    p.add_argument('--val-fraction', type=float, default=.1, help='Rollouts held out for the validation loss')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    sys.path.append(str(args.pipeline.resolve()))
    import torch
    from common.torch_utils import amp_dtype, autocast
    from policy.backbone import DFPolicy, PolicyConfig
    from policy.data import GoalData
    from policy.model import GoalPolicy, window_indices

    device = 'cuda'
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    init = args.init or args.pipeline/'checkpoints/policy.pt'
    blob = torch.load(init, map_location='cpu', weights_only=True)
    model = GoalPolicy(DFPolicy(PolicyConfig(**blob['config']))).to(device)
    model.load_state_dict(blob['state_dict'])
    model.train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    demos = GoalData(args.cache, args.latents, device)

    # the rollouts back to back, laid out like latents.f16 (first frame and action limit per frame)
    files = sorted(f for folder in args.rollouts for f in folder.glob('scene*.npz'))
    rng = np.random.default_rng(args.seed)
    z, actions, first, limit, pools, start = [], [], [], [], ([], []), 0
    for f in files:
        spans, ez, ea = segments(f)
        n = len(ez)
        z.append(ez), actions.append(ea)
        first.append(np.full(n, start)), limit.append(np.full(n, start+n-1))  # the last frame is a goal only
        pools[rng.random() < args.val_fraction].extend(
            np.arange(start+a, start+min(b, n-2)+1).repeat(2 if k >= 3 else 1) for a, b, k in spans)
        start += n
    tensor = lambda x: torch.from_numpy(np.concatenate(x)).to(device)
    own_z, own_first, own_limit = tensor(z), tensor(first), tensor(limit)
    a_mean, a_std = (torch.tensor(blob['info'][k], device=device) for k in ('action_mean', 'action_std'))
    own_a = ((tensor(actions)-a_mean)/a_std).to(amp_dtype())
    own_train, own_val = tensor(pools[0]), tensor(pools[1])
    print(json.dumps(dict(rollouts=len(files), own_train_anchors=len(own_train), own_val_anchors=len(own_val),
                          demo_train_anchors=len(demos.train_anchors))), flush=True)

    def own_batch(anchors, generator):
        offsets = torch.randint(1, 17, (len(anchors),), device=device, generator=generator)
        ctx, act, mask, goal, remaining = window_indices(anchors, own_first, own_limit, 3, 16, offsets)
        return demos.base.normalize(own_z[ctx]), demos.base.normalize(own_z[goal]), remaining, own_a[act].float(), mask

    generator = torch.Generator(device=device).manual_seed(args.seed)
    draw = lambda pool, n: pool[torch.randint(len(pool), (n,), device=device, generator=generator)]
    n_own = round(args.batch*args.own)
    dtype = amp_dtype(training=True)

    @torch.no_grad()
    def validate():
        g, out = torch.Generator(device=device).manual_seed(321), {}
        for name, pool, make in (('demo_val', demos.val_anchors, demos.batch), ('own_val', own_val, own_batch)):
            pick, total = pool[torch.randperm(len(pool), device=device, generator=g)[:8192]], 0.
            for i in range(0, len(pick), 1024):
                with autocast(dtype):
                    total += float(ema.loss(*make(pick[i:i+1024], g), g))*len(pick[i:i+1024])
            out[name] = round(total/len(pick), 5)
        return out

    def save(path, step, validation):
        info = dict(blob['info'], finetune=dict(init=str(init), step=step, own=args.own, lr=args.lr, steps=args.steps, lead=LEAD,
                                                 hold=HOLD, rollouts=len(files), own_train_anchors=len(own_train),
                                                 validation=validation))
        torch.save(dict(kind=blob['kind'], state_dict=ema.state_dict(), config=blob['config'], info=info), path)

    decay, other = [], []
    for name, param in model.named_parameters():
        (decay if param.ndim >= 2 and name != 'backbone.pos' else other).append(param)
    optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=.01), dict(params=other, weight_decay=0.)],
                                  lr=args.lr, betas=(.9, .95), fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1., (s+1)/500)*.5*(1+math.cos(math.pi*min(1., s/args.steps))))
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(step=0, **validate())), flush=True)
    losses = []
    for step in range(1, args.steps+1):
        parts = [demos.batch(draw(demos.train_anchors, args.batch-n_own), generator),
                 own_batch(draw(own_train, n_own), generator)]
        with autocast(dtype):
            loss = model.loss(*[torch.cat(x) for x in zip(*parts)], generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step(), scheduler.step()
        with torch.no_grad():
            rate = min(.999, (1+step)/(10+step))
            for e, param in zip(ema.parameters(), model.parameters()):
                e.lerp_(param, 1-rate)
        losses.append(float(loss))
        if step % 100 == 0:
            row = dict(step=step, loss=round(sum(losses)/len(losses), 5), lr=scheduler.get_last_lr()[0])
            losses = []
            if step % args.save_every == 0 or step == args.steps:
                row.update(validate())
                save(args.out/f'policy-step{step}.pt', step, row)
            print(json.dumps(row), flush=True)
    (args.out/'policy.pt').write_bytes((args.out/f'policy-step{args.steps}.pt').read_bytes())


if __name__ == '__main__':
    main()
