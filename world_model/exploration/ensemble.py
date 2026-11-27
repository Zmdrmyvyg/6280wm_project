"""Five bootstrapped one-block predictors,only for exploration acquisition scores.

This is an adaptation of Plan2Explore's latent-disagreement acquisition idea,
not a reproduction of its Dreamer policy/world-model architecture.
"""
import copy
import json
import time
import numpy as np
import torch
from torch import nn
from common import ROOT,RUN,BASE,index,check_sources,write,sha


class Ensemble(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(893,512),nn.GELU(),nn.Linear(512,512),nn.GELU(),nn.Linear(512,768)) for _ in range(5)])

    def forward(self,z,actions):
        x=torch.cat((z,actions),-1)
        return torch.stack([z+head(x) for head in self.heads])

    @torch.no_grad()
    def disagreement(self,z,actions):return self(z,actions).var(0,unbiased=False).mean(-1)


def load():
    blob=torch.load(RUN/'ensemble/best.pt',map_location='cpu',weights_only=False)
    model=Ensemble().cuda().eval().requires_grad_(False);model.load_state_dict(blob['state_dict'])
    return model,blob


def main():
    torch.set_num_threads(2);torch.manual_seed(937);manifest=check_sources();data=index()
    out=RUN/'ensemble';out.mkdir(exist_ok=True)
    if (out/'completion.json').exists():return
    zpath=ROOT/'runs/frozen_dinov2_20261124/latents/latents.f16'
    apath=ROOT/'dataset/derived/jepa-cache-4cube-20k/actions.f32'
    n=data['frames'];free,_=torch.cuda.mem_get_info()
    assert free>n*(768*2+125*4)+3_000_000_000,'Need enough free cache memory'
    z=torch.from_numpy(np.memmap(zpath,np.float16,'c',shape=(n,768))).cuda()
    actions=torch.from_numpy(np.memmap(apath,np.float32,'c',shape=(n,125))).cuda()
    from stack_fourier.model import load_fourier
    wm,_=load_fourier(BASE/'snapshots/wm.pt')
    mean,std,am,ast=[v.detach().clone() for v in (wm.z_mean,wm.z_std,wm.a_mean,wm.a_std)]
    meta=json.loads((zpath.parent/'latents.json').read_text())
    assert meta['dim']==768 and meta['encoder_sha256']==manifest['files']['encoder.pt']
    torch.testing.assert_close(mean,torch.tensor(meta['mean'],device='cuda'),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(std,torch.tensor(meta['std'],device='cuda'),atol=1e-6,rtol=1e-6)
    del wm
    # Whole original train/validation splits. Exclude terminal placeholder actions.
    ids={};episode=torch.full((n,),-1,device='cuda',dtype=torch.int32)
    for split in ('train','val'):
        chunks=[]
        for e in data['episodes']:
            if e['split']!=split:continue
            chunks.append(np.arange(e['start'],e['start']+e['length']-1,dtype=np.int64))
            if split=='train':episode[e['start']:e['start']+e['length']-1]=len(chunks)-1
        ids[split]=torch.from_numpy(np.concatenate(chunks)).cuda()
    weights=torch.from_numpy(np.random.default_rng(937).poisson(1,size=(5,15990)).astype(np.float32)).cuda()
    model=Ensemble().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    config=dict(heads=5,architecture='(normalizedDINO768+normalized5x25action)-512GELU-512GELU-768delta',
        bootstrap='independent episode-level Poisson(1) weights;train-only',batch=8192,lr=3e-4,max_epochs=100,patience=5,
        original_train_transitions=len(ids['train']),original_val_transitions=len(ids['val']),
        encoder_sha256=manifest['files']['encoder.pt'],index_sha256=sha(ROOT/'dataset/derived/jepa-cache-4cube-20k/index.json'),
        acquisition='variance over predicted next normalized latents;auxiliary only,not deployed dynamics',
        selection='individual full-validation MSE;test and300benchmark untouched')
    write(out/'config.json',config)
    best=[float('inf')]*5;best_epoch=[0]*5;selected=[None]*5;logs=[]
    def batch(part):
        return (z[part].float()-mean)/std,(actions[part].reshape(-1,5,25)-am)/ast.clamp_min(.01),(z[part+1].float()-mean)/std
    for epoch in range(1,101):
        started=time.monotonic();model.train();order=ids['train'][torch.randperm(len(ids['train']),device='cuda')]
        losses=torch.zeros(5,device='cuda');total=0
        for part in order.split(8192):
            x,u,y=batch(part)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(x,u.flatten(1))
            per=(pred.float()-y).square().mean(-1);w=weights[:,episode[part].long()]
            loss=((per*w).sum(1)/w.sum(1).clamp_min(1)).sum()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            losses+=per.detach().sum(1);total+=len(part)
        model.eval();val=torch.zeros(5,device='cuda')
        with torch.no_grad():
            for part in ids['val'].split(16384):
                x,u,y=batch(part)
                val+=(model(x,u.flatten(1))-y).square().mean(-1).sum(1)
        values=(val/len(ids['val'])).cpu().tolist()
        for i,value in enumerate(values):
            if value<best[i]-1e-5:
                best[i]=value;best_epoch[i]=epoch
                selected[i]={k:v.detach().cpu().clone() for k,v in model.heads[i].state_dict().items()}
        row=dict(epoch=epoch,train_mse=(losses/total).cpu().tolist(),val_mse=values,wall_s=time.monotonic()-started)
        logs.append(row);write(out/'log.json',logs);print(json.dumps(row),flush=True)
        if all(epoch-e>=5 for e in best_epoch):break
    for head,state in zip(model.heads,selected):head.load_state_dict(state)
    temporary=out/'best.partial';torch.save(dict(state_dict=model.cpu().state_dict(),config=config,best_epochs=best_epoch,validation_mse=best),temporary);temporary.replace(out/'best.pt')
    write(out/'completion.json',dict(complete=True,epochs=epoch,best_epochs=best_epoch,validation_mse=best,checkpoint_sha256=sha(out/'best.pt'),
        limitation='Acquisition heuristic;ensemble disagreement is not a calibrated prediction-error probability'))


if __name__=='__main__':main()
