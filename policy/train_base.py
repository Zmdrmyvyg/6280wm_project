# Adapted from the course train_policy.py; optimizer,loss,EMA and validation
# are unchanged. Add full optimizer/RNG checkpointing for the cluster12h limit.
"""Stage 3. Train the diffusion-forcing latent policy (single GPU, data resident on the GPU).

Checkpoints hold EMA weights plus everything the closed-loop agent needs
(encoder path, latent mean/std, and action mean/std).
"""
import argparse
import copy
import hashlib
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import torch

from common.torch_utils import amp_dtype, autocast
from policy.backbone import DFPolicy, LatentData, PolicyConfig, load_policy, save_policy as upstream_save_policy
from world_model.training_support import write as atomic_json

def save_policy(path,model,info):
    temporary=path.with_suffix('.partial');upstream_save_policy(temporary,model,info);temporary.replace(path)


def initialize_from_policy(model, ema, path, action_mean, action_std):
    """Transfer weights only;new representation keeps its own data metadata."""
    source, source_info = load_policy(path, next(model.parameters()).device)
    if asdict(source.cfg) != asdict(model.cfg):
        raise ValueError('Warm-start policy architecture changed')
    for name, expected in [('action_mean', action_mean), ('action_std', action_std)]:
        torch.testing.assert_close(torch.as_tensor(source_info[name], dtype=torch.float32).cpu(),
                                   torch.as_tensor(expected, dtype=torch.float32).cpu(), atol=1e-6, rtol=1e-6)
    model.load_state_dict(source.state_dict(), strict=True)
    ema.load_state_dict(source.state_dict(), strict=True)
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return dict(path=str(path), sha256=digest.hexdigest(), source_step=source_info.get('step'),
                source_encoder_sha256=source_info.get('encoder_sha256'),
                transferred='network weights only;fresh optimizer,scheduler,RNG and step count',
                representation='new encoder/cache metadata;no inherited latent coordinates')


@torch.no_grad()
def evaluate(model, val, generator, batch=4096):
    z, actions, mask = val.sample(generator, batch)
    dtype = amp_dtype(training=True)
    with autocast(dtype):
        loss = float(model.loss(z, actions, mask, generator))
        out = dict(val_loss=loss)
        for h in sorted({1, 4, model.cfg.horizon}):
            for lag in (0, 1) if h > 1 else (0,):
                pred = model.sample(z, h, lag=lag, generator=generator)
                err = (pred-actions[:, :h]).square().mean(-1)
                m = mask[:, :h]
                out[f'mse_h{h}_lag{lag}_first'] = float(err[:, 0][m[:, 0]].mean())
                out[f'mse_h{h}_lag{lag}_all'] = float((err*m).sum()/m.sum())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--latents', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--context', type=int, default=1)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=200000)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=5000)
    p.add_argument('--save-every', type=int, default=20000)
    p.add_argument('--max-sigma', type=float, default=None, help='Train only on episodes with action noise <= this')
    p.add_argument('--resume', type=Path)
    p.add_argument('--init-policy', type=Path, help='Warm-start network/EMA weights only;new encoder coordinates and fresh optimizer')
    p.add_argument('--intrinsic-early-stop',action='store_true')
    p.add_argument('--run-seconds', type=float, default=41400)
    p.add_argument('--seed', type=int, default=0)
    from common.config import load_config
    p.set_defaults(**load_config('policy')['base_training'])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    train = LatentData(args.cache, args.latents, 'train', args.context, args.horizon, device, args.max_sigma)
    val = LatentData(args.cache, args.latents, 'val', args.context, args.horizon, device, args.max_sigma)
    stats = json.loads((args.latents/'latents.json').read_text())
    representation = dict(encoder_sha256=stats.get('encoder_sha256'), dim=stats['dim'],
                          mean=stats['mean'], std=stats['std'])
    cfg = PolicyConfig(latent_dim=stats['dim'], context=args.context, horizon=args.horizon, dim=args.dim,
                       depth=args.depth, heads=args.heads, mlp=4*args.dim)
    model = DFPolicy(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    initialization = None
    if args.init_policy is not None and not (args.resume is not None and args.resume.exists()):
        initialization = initialize_from_policy(model, ema, args.init_policy, train.a_mean, train.a_std)
    decay_params, other_params = [], []
    for name, prm in model.named_parameters():
        (decay_params if prm.ndim >= 2 and name != 'pos' else other_params).append(prm)
    opt = torch.optim.AdamW([dict(params=decay_params, weight_decay=args.weight_decay),
                             dict(params=other_params, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    info = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, encoder=stats['model'],
                latents=str(args.latents), z_mean=stats['mean'], z_std=stats['std'],
                action_mean=train.a_mean.tolist(), action_std=train.a_std.tolist(),
                train_anchors=len(train.anchors), val_anchors=len(val.anchors),
                parameters=sum(prm.numel() for prm in model.parameters()),encoder_kind=stats.get('encoder_kind','official'),encoder_sha256=stats.get('encoder_sha256'))
    if args.init_policy is not None:
        info['warm_start'] = initialization or dict(path=str(args.init_policy), resumed_matching_training=True)
    gen = torch.Generator(device).manual_seed(args.seed)
    val_gen = torch.Generator(device)
    start_step = 0
    if args.resume is not None and args.resume.exists():
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if state['config'] != asdict(cfg): raise ValueError('Resume architecture changed')
        if state['args'].get('init_policy') != args.init_policy: raise ValueError('Resume warm-start source changed')
        for key in ('cache', 'latents'):
            if Path(state['args'][key]) != getattr(args, key): raise ValueError(f'Resume data source changed: {key}')
        if (args.init_policy is not None or 'representation' in state) and state.get('representation') != representation:
            raise ValueError('Resume encoder or latent normalization changed')
        if args.init_policy is not None:
            info['warm_start'] = state['warm_start']
        for key in ('steps','batch','context','horizon','seed','max_sigma','lr','weight_decay','warmup','ema'):
            if state['args'][key] != getattr(args,key): raise ValueError(f'Resume setting changed: {key}')
        model.load_state_dict(state['model']); ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler'])
        gen.set_state(state['generator'].cpu())
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        start_step=state['step']
        print(json.dumps(dict(stage='resumed',step=start_step)),flush=True)
    (args.out/'run.json').write_text(json.dumps(dict(config=asdict(cfg), **info), indent=1))
    print(json.dumps(dict(stage='start', train_anchors=len(train.anchors), val_anchors=len(val.anchors),
                          parameters=info['parameters'])), flush=True)
    from common.early_stop import EarlyStopping
    early=EarlyStopping(patience=5,min_steps=50000,min_relative_delta=.001)
    if start_step and 'early' in state:early=EarlyStopping.from_state_dict(state['early'])
    def save_training(step):
        path=args.out/'last-training.pt';temporary=path.with_suffix('.tmp')
        state=dict(step=step,config=asdict(cfg),args=vars(args),model=model.state_dict(),
            ema=ema.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
            generator=gen.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),early=early.state_dict(),
            warm_start=info.get('warm_start'),representation=representation)
        torch.save(state,temporary);os.replace(temporary,path)
    run_start=time.monotonic()
    log = open(args.out/'train-log.jsonl', 'a')
    t0, running = time.time(), []
    for step in range(start_step+1, args.steps+1):
        z, actions, mask = train.sample(gen, args.batch)
        with autocast(dtype):
            loss = model.loss(z, actions, mask, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.,error_if_nonfinite=True))
        opt.step()
        sched.step()
        with torch.no_grad():
            ema_decay = min(args.ema, (1+step)/(10+step))
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1-ema_decay)
        running.append((loss.item(), grad))
        if step % 100 == 0 or step == args.steps:
            loss_avg, grad_avg = [sum(v)/len(v) for v in zip(*running)]
            row = dict(step=step, loss=loss_avg, grad_norm=grad_avg, lr=sched.get_last_lr()[0],
                       steps_per_s=len(running)/(time.time()-t0))
            running, t0 = [], time.time()
            if step % args.eval_every == 0 or step == args.steps:
                val_gen.manual_seed(1234)
                row['eval'] = evaluate(ema, val, val_gen)
                if args.intrinsic_early_stop:
                    chosen=early.update(step,row['eval']['val_loss'])
                    if chosen['new_best']:save_policy(args.out/'best-policy.pt',ema,dict(info,step=step,validation=row['eval']))
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
        if step % 5000 == 0 or step == args.steps:
            save_training(step)
        if args.intrinsic_early_stop and early.should_stop:break
        if step % 100 == 0 and step < args.steps and time.monotonic()-run_start >= args.run_seconds:
            save_training(step)
            (args.out/'resume_required.json').write_text(json.dumps(dict(step=step)))
            print(json.dumps(dict(stage='requeue_required',step=step)),flush=True)
            return
    if args.intrinsic_early_stop:
        import shutil
        shutil.copyfile(args.out/'best-policy.pt',args.out/'policy.partial');(args.out/'policy.partial').replace(args.out/'policy.pt')
    else:save_policy(args.out/'policy.pt',ema,dict(info,step=step))
    atomic_json(args.out/'completion.json',dict(step=step,complete=True,early_stopped=early.should_stop,selected_best_step=early.best_step,best_val_loss=early.best_score))


if __name__ == '__main__':
    main()
