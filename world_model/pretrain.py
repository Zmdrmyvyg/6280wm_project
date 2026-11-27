"""Train Fourier only on verified,stationary frozen DINOv2 latents."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from world_model.model import StackFourier
from common.epoch_sampling import EpochSampler
from common.early_stop import EarlyStopping
from common.scheduler import make_scheduler
from world_model.training_support import write as atomic_json
from world_model.training_support import sha
from common.config import PROJECT_ROOT,load_config

class FrozenFourier(StackFourier):
    def forward(self,embeddings,normalized_controls):
        return self.dynamics.rollout(embeddings,normalized_controls)[...,-1,:]

class Data:
    def __init__(self,cache,latents,encoder,device):
        cache=Path(cache)
        self.index=json.loads((cache/'index.json').read_text());self.stats=json.loads((latents/'latents.json').read_text())
        assert self.stats['index_sha256']==sha(cache/'index.json') and len(self.index['episodes'])==20000
        assert self.stats['dim']==768 and self.stats['encoder_sha256']==sha(encoder)
        self.z=torch.from_numpy(np.array(np.memmap(latents/'latents.f16',np.float16,'r',shape=(self.index['frames'],768)))).to(device)
        self.actions=torch.from_numpy(np.array(np.memmap(cache/'actions.f32',np.float32,'r',shape=(self.index['frames'],125)))).to(device)
        self.splits={}
        for split,expected in [('train',15990),('val',1991),('test',2019)]:
            episodes=[e for e in self.index['episodes'] if e['split']==split];assert len(episodes)==expected
            # The cache includes recorded post-control settling transitions.
            # control_steps counts policy-controlled steps, not total recorded steps.
            for e in episodes:assert e['length']>3 and e['control_steps']>=0
            self.splits[split]=episodes
        episodes=self.splits['train'];self.starts=np.array([e['start'] for e in episodes]);self.counts=np.array([e['length']-3 for e in episodes]);self.cum=self.counts.cumsum()
    def window_ids(self,values):
        e=np.searchsorted(self.cum,values,side='right');return self.starts[e]+values-(self.cum[e]-self.counts[e])
    def batch(self,starts,horizon):
        idx=torch.as_tensor(starts,device=self.z.device)[:,None]+torch.arange(horizon+1,device=self.z.device)[None]
        return self.z[idx].float(),self.actions[idx[:,:-1]].reshape(len(starts),horizon,5,25)

@torch.no_grad()
def validate(model,data,split,rank,world,action_checks=False):
    rng=np.random.default_rng(937);starts=[e['start']+int(rng.integers(e['length']-16)) for e in data.splits[split]][rank::world]
    sums=torch.zeros(13,device='cuda',dtype=torch.float64)
    for first in range(0,len(starts),64):
        z,actions=data.batch(starts[first:first+64],16);target=model.normalize_z(z);pred=model.block_rollout(target[:,0],actions);n=len(z)
        for j,h in enumerate((1,4,16)):
            error=pred[:,h-1]-target[:,h];sums[j]+=error.square().mean()*n;sums[3+j]+=(target[:,0]-target[:,h]).square().mean()*n
            sums[6+j]+=(error*model.z_std.clamp_min(1e-4)).square().mean()*n
        if action_checks:
            shuffle=model.block_rollout(target[:,0],actions.roll(1,0));zero=model.block_rollout(target[:,0],torch.zeros_like(actions))
            sums[9]+=(shuffle[:,3]-target[:,4]).square().mean()*n;sums[10]+=(zero[:,3]-target[:,4]).square().mean()*n
        sums[12]+=n
    dist.all_reduce(sums);result=dict(episodes=int(sums[12]))
    for j,h in enumerate((1,4,16)):
        mse=float(sums[j]/sums[12]);hold=float(sums[3+j]/sums[12])
        result.update({f'mse_h{h}':mse,f'hold_mse_h{h}':hold,f'raw_mse_h{h}':float(sums[6+j]/sums[12]),f'skill_h{h}':1-mse/max(hold,1e-20)})
    if action_checks:result.update(shuffled_action_mse_h4=float(sums[9]/sums[12]),zero_action_mse_h4=float(sums[10]/sums[12]))
    return result

def main():
    cfg=load_config('world_model')['pretraining']
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--latents',type=Path,required=True)
    p.add_argument('--encoder',type=Path,default=PROJECT_ROOT/'checkpoints/encoder.pt')
    p.add_argument('--max-epochs',type=int,default=cfg['max_epochs']);p.add_argument('--learning-rate',type=float,default=cfg['lr']);p.add_argument('--evaluate-only',action='store_true');a=p.parse_args()
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world in (1,8)
    torch.cuda.set_device(local);torch.set_num_threads(4);dist.init_process_group('nccl');torch.manual_seed(42)
    a.run.mkdir(parents=True,exist_ok=True)
    settings_path=a.run/'optimizer_settings.json'
    if settings_path.exists():a.learning_rate=float(json.loads(settings_path.read_text())['learning_rate'])
    data=Data(a.cache,a.latents,a.encoder,'cuda');sampler=EpochSampler(int(data.cum[-1]),world=world);max_steps=a.max_epochs*sampler.steps_per_epoch
    visual=torch.load(a.encoder,map_location='cpu',weights_only=False)
    config=dict(visual['config'],seed=42,max_epochs=a.max_epochs,steps_per_epoch=sampler.steps_per_epoch,max_steps=max_steps,training_windows=int(data.cum[-1]),
        global_batch=128,optimizer='AdamW',lr=a.learning_rate,weight_decay=.001,training_pairs=3,primitive_steps_per_pair=5,
        loss='GitHub endpoint prediction MSE;only Fourier parameters trainable',sigreg_weight=0,
        sigreg_reason='Encoder/projector fixed;feature regularization has no gradient to Fourier',
        data_splits=dict(train=15990,val=1991,test=2019),normalization='train-only frozen latent mean/std and source train-only primitive action mean/std',
        encoder_sha256=sha(a.encoder),latent_index_sha256=data.stats['index_sha256'],precision='BF16 mixed;FP32 optimizer',
        encoder_update=False,projector_update=False,visual_weight_update=False)
    model=FrozenFourier(config,data.stats['mean'],data.stats['std'],data.index['action_mean'],data.index['action_std']).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=.001);scheduler=make_scheduler(opt,max_steps)
    early=EarlyStopping(patience=5,min_steps=20000,min_relative_delta=.005);step0=0;best=float('inf');best_step=0;bad_validation=0
    if not a.evaluate_only and (a.run/'last.pt').exists():
        blob=torch.load(a.run/'last.pt',map_location='cpu',weights_only=False)
        assert blob['config']['encoder_sha256']==config['encoder_sha256']
        assert all(blob['config'][k]==config[k] for k in ('max_steps','lr','training_windows'))
        model.load_state_dict(blob['state_dict']);opt.load_state_dict(blob['optimizer']);scheduler.load_state_dict(blob['scheduler']);early=EarlyStopping.from_state_dict(blob['early_stopping'])
        step0=blob['step'];best=blob['best'];best_step=blob['best_step'];bad_validation=blob.get('bad_validation',0)
    if a.evaluate_only:
        blob=torch.load(a.run/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(blob['state_dict'])
        metrics=validate(model,data,'test',rank,world,True)
        if rank==0:atomic_json(a.run/'heldout.json',dict(complete=True,checkpoint_sha256=sha(a.run/'best.pt'),**metrics,interpretation='Recorded heldout prediction and action sensitivity;not closed-loop task success'))
        dist.destroy_process_group();return
    ddp=DDP(model,device_ids=[local],broadcast_buffers=False);started=time.monotonic()
    if rank==0:atomic_json(a.run/'config.json',config)
    def save(step,metrics):
        nonlocal best,best_step
        if metrics and metrics['mse_h4']<best:
            best=metrics['mse_h4'];best_step=step
            if rank==0:
                model.save(a.run/'best.pt',visual_state_dict=visual['visual_state_dict'],step=step,validation=metrics)
        if rank==0:
            model.save(a.run/'last.pt',visual_state_dict=visual['visual_state_dict'],step=step,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),early_stopping=early.state_dict(),best=best,best_step=best_step,bad_validation=bad_validation)
        dist.barrier()
    if step0==0:
        metrics=validate(model,data,'val',rank,world);save(0,metrics)
        if rank==0:
            with (a.run/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=0,**metrics))+'\n')
    for step in range(step0+1,max_steps+1):
        actual,actions=data.batch(data.window_ids(sampler.indices(step,rank)),3);z=model.normalize_z(actual)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            # DDP forwards each primitive transition through the model wrapper below.
            prediction=ddp(z[:,:-1],model.controls(actions))
            loss=(prediction-z[:,1:]).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Fourier loss')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();scheduler.step()
        if step%100==0 or step==step0+1:
            row=dict(step=step,epoch=step/sampler.steps_per_epoch,loss=float(loss.detach()),grad_norm=float(grad),elapsed_s=time.monotonic()-started,world_size=world,gpu=torch.cuda.get_device_name())
            if rank==0:
                with (a.run/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
        metrics=None
        if step in (500,1000) or step%5000==0 or step%sampler.steps_per_epoch==0:
            metrics=validate(model,data,'val',rank,world)
            if step%sampler.steps_per_epoch==0:early.update(step,metrics['mse_h4'])
            if rank==0:
                with (a.run/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,epoch=step/sampler.steps_per_epoch,**metrics))+'\n')
            bad_validation=bad_validation+1 if metrics['mse_h4']>max(3*metrics['hold_mse_h4'],5*best) else 0
            if bad_validation>=3:
                if rank==0:atomic_json(a.run/'health_failed.json',dict(complete=False,step=step,reason='Three consecutive full-validation errors exceed both3x hold and5x best',metrics=metrics))
                raise FloatingPointError('Repeated severe validation divergence;not a completed model')
        if step==step0+1:
            assert all(name.startswith('dynamics.') for name,p in model.named_parameters() if p.requires_grad)
            if rank==0:print('VERIFIED_ONLY_FOURIER_TRAINABLE',flush=True)
        stop=time.monotonic()-started>39600
        end=os.environ.get('FROZEN_JOB_END_TIME') or os.environ.get('SLURM_JOB_END_TIME')
        if end:stop=stop or time.time()>int(end)-600
        if step%100==0:
            flag=torch.tensor(int(stop),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MAX);stop=bool(flag.item())
        else:stop=False
        if step%1000==0 or metrics or stop or early.should_stop:save(step,metrics)
        if early.should_stop or step==max_steps:
            if rank==0:atomic_json(a.run/'completion.json',dict(complete=True,step=step,epochs=step/sampler.steps_per_epoch,early_stopped=early.should_stop,selected_best_step=best_step,best_validation_mse_h4=best,max_epochs=a.max_epochs))
            break
        if stop:
            if rank==0:atomic_json(a.run/'resume_required.json',dict(step=step))
            break
    dist.destroy_process_group()

if __name__=='__main__':main()
