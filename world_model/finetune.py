"""Warm-start only Fourier dynamics;fixed DINO768,normalization,policy,count head.

Mean squared error over all16block endpoints,50%full-original replay.
No SIGReg or task-count loss is introduced. Acquisition epochs enumerate all
256000new candidate sequences;the full original replay sampler cycles separately.
"""
import argparse
from pathlib import Path
import json
import math
import os
import time
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from world_model.training_support import write,sha
from common.config import load_config
from world_model.model import load_fourier
from world_model.data import OriginalData,validate_original
from common.epoch_sampling import EpochSampler


class Rollout(nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,z,actions):return self.model.block_rollout(z,actions)


def new_data(run,split):
    return {key:torch.from_numpy(np.load(run/f'{split}-{key}.npy',mmap_mode='c')).cuda() for key in ('ctx','goal','native','target','counts')}


@torch.no_grad()
def validate(model,original,data,rank,world):
    recorded=validate_original(model,original,rank,world)
    # ALL1600independent validation anchors and all16executed candidates.
    sums=torch.zeros(4,device='cuda',dtype=torch.float64)
    for anchor in range(rank,len(data['ctx']),world):
        z=data['ctx'][anchor,-1].float().expand(16,-1)
        prediction=model.block_rollout(z,data['native'][anchor])
        error=(prediction-data['target'][anchor].float()).square().mean(-1)
        sums[:3]+=error[:,[0,3,15]].sum(0);sums[3]+=16
    dist.all_reduce(sums)
    return dict(original=recorded,acquired={f'mse_h{h}':float(sums[j]/sums[3]) for j,h in enumerate((1,4,16))},
        acquired_candidate_trajectories=int(sums[3]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--latents',type=Path,required=True)
    p.add_argument('--packed',type=Path,required=True);p.add_argument('--initial-checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();cfg=load_config('world_model')['training']
    a.max_epochs=cfg['max_epochs'];RUN=a.out
    torch.set_num_threads(2);rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world in (1,8);torch.cuda.set_device(local);dist.init_process_group('nccl');torch.manual_seed(937)
    manifest={'files':{'wm.pt':sha(a.initial_checkpoint),'encoder.pt':json.loads((a.latents/'latents.json').read_text())['encoder_sha256']}}
    assert json.loads((a.packed/'complete.json').read_text())['complete']
    out=RUN;out.mkdir(parents=True,exist_ok=True)
    if (out/'completion.json').exists():dist.destroy_process_group();return
    original=OriginalData(a.cache,a.latents,'cuda')
    new=new_data(a.packed,'train');val=new_data(a.packed,'val');model,initial=load_fourier(a.initial_checkpoint)
    initial_fixed={k:v.detach().clone() for k,v in model.state_dict().items() if not k.startswith('dynamics.')}
    model.dynamics.requires_grad_(True);model.train()
    assert all(name.startswith('dynamics.') for name,p in model.named_parameters() if p.requires_grad)
    starts=np.array([e['start'] for e in original.splits['train']]);counts=np.array([e['length']-16 for e in original.splits['train']]);cum=counts.cumsum()
    old_sampler=EpochSampler(int(cum[-1]),global_batch=cfg['original_batch_size'],world=world,seed=937)
    new_sampler=EpochSampler(len(new['ctx'])*16,global_batch=cfg['exploration_batch_size'],world=world,seed=1937)
    max_steps=a.max_epochs*new_sampler.steps_per_epoch
    optimizer=torch.optim.AdamW(model.dynamics.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:.5*(1+math.cos(math.pi*min(s,max_steps)/max_steps)))
    configuration=dict(init_sha256=manifest['files']['wm.pt'],encoder_sha256=manifest['files']['encoder.pt'],
        global_batch=cfg['global_batch_size'],original_replay_fraction=.5,original_training_pool_windows=int(cum[-1]),new_candidate_trajectories=len(new['ctx'])*16,
        max_epochs=a.max_epochs,epoch_definition='one complete new-candidate sequence pass;original replay cycles independently',
        steps_per_epoch=new_sampler.steps_per_epoch,max_steps=max_steps,learning_rate=1e-5,weight_decay=.001,
        loss='plain normalized latent endpoint MSE averaged over16blocks;half full-original replay',
        frozen='encoder/projector,latent/action normalization,policy,count readout',patience_checks=5,minimum_steps=20000,validation_every=1000,
        selection='lowest acquired8sMSE subject to original validation2s/8sMSE<=110%of initialization;test/benchmark not used',
        data_sha256=sha(a.packed/'provenance.json'))
    if rank==0:write(out/'config.json',configuration)
    step0=0;best=reference=float('inf');best_step=0;bad=0;base=None
    if (out/'last.pt').exists():
        blob=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert blob['finetune_config']==configuration
        model.load_state_dict(blob['state_dict']);optimizer.load_state_dict(blob['optimizer']);scheduler.load_state_dict(blob['scheduler'])
        step0=blob['step'];best=blob['best'];reference=blob['reference'];best_step=blob['best_step'];bad=blob['bad'];base=blob['base_validation']
    ddp=DDP(Rollout(model),device_ids=[local],broadcast_buffers=False)
    def save(name,step,metrics=None,training=False):
        if rank==0:
            extra=dict(visual_state_dict=initial.get('visual_state_dict'),step=step,validation=metrics,finetune_config=configuration)
            if training:extra.update(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),best=best,reference=reference,best_step=best_step,bad=bad,base_validation=base)
            model.save(out/name,**extra)
        dist.barrier()
    if step0==0:
        base=validate(model,original,val,rank,world);best=reference=base['acquired']['mse_h16']
        if rank==0:write(out/'baseline_validation.json',base)
        save('best.pt',0,base);save('last.pt',0,base,True)
    started=time.monotonic()
    for step in range(step0+1,max_steps+1):
        values=old_sampler.indices(step,rank);episode=np.searchsorted(cum,values,side='right');ids=starts[episode]+values-(cum[episode]-counts[episode])
        old_z,old_a=original.batch(ids,16);old_z=model.normalize_z(old_z)
        values=torch.from_numpy(new_sampler.indices(step,rank).copy()).cuda();anchor=values//16;candidate=values%16
        z=torch.cat((old_z[:,0],new['ctx'][anchor,-1].float()))
        native=torch.cat((old_a,new['native'][anchor,candidate]))
        target=torch.cat((old_z[:,1:],new['target'][anchor,candidate].float()))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):prediction=ddp(z,native)
        loss=(prediction.float()-target).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite fine-tuning loss')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.dynamics.parameters(),1.,error_if_nonfinite=True);optimizer.step();scheduler.step()
        if step%100==0 and rank==0:
            row=dict(step=step,epoch=step/new_sampler.steps_per_epoch,loss=float(loss.detach()),grad_norm=float(grad),elapsed_s=time.monotonic()-started)
            with (out/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        metrics=None
        if step%cfg['validation_every']==0 or step==max_steps:
            metrics=validate(model,original,val,rank,world)
            compatible=all(metrics['original'][f'mse_h{h}']<=1.1*base['original'][f'mse_h{h}'] for h in (4,16))
            score=metrics['acquired']['mse_h16'] if compatible else float('inf')
            if score<best:best=score;best_step=step;save('best.pt',step,metrics)
            if score<reference*(1-cfg['early_relative_delta']):reference=score;bad=0
            elif step>=cfg['early_min_steps']:bad+=1
            if rank==0:
                with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,compatible=compatible,best_step=best_step,metrics=metrics))+'\n')
        stop_flag=torch.tensor(0,device='cuda')
        if step%100==0:
            end=os.environ.get('SLURM_JOB_END_TIME')
            stop_flag.fill_(int(time.monotonic()-started>3*3600 or (bool(end) and time.time()>int(end)-600)));dist.all_reduce(stop_flag,op=dist.ReduceOp.MAX)
        end_training=bad>=cfg['early_patience'] or step==max_steps
        if metrics or stop_flag.item() or end_training:
            for k,v in initial_fixed.items():assert torch.equal(model.state_dict()[k],v),'Normalization changed'
            save('last.pt',step,metrics,True)
        if end_training:
            if rank==0:write(out/'completion.json',dict(complete=True,step=step,epochs=step/new_sampler.steps_per_epoch,early_stopped=bad>=5,best_step=best_step,best_acquired_validation_mse_h16=best))
            break
        if stop_flag.item():
            if rank==0:write(out/f'resume_required-{os.environ["SLURM_JOB_ID"]}.json',dict(step=step))
            break
    dist.destroy_process_group()


if __name__=='__main__':main()
