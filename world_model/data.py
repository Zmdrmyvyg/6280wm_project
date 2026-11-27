import json
from pathlib import Path
import numpy as np
import torch
class OriginalData:
    def __init__(self,cache,latents,device='cuda'):
        self.index=json.loads((Path(cache)/'index.json').read_text())
        self.stats=json.loads((Path(latents)/'latents.json').read_text())
        assert len(self.index['episodes'])==20000 and self.stats['dim']==768
        n=self.index['frames']
        self.z=torch.from_numpy(np.array(np.memmap(Path(latents)/'latents.f16',np.float16,'r',shape=(n,768)))).to(device)
        self.actions=torch.from_numpy(np.array(np.memmap(Path(cache)/'actions.f32',np.float32,'r',shape=(n,125)))).to(device)
        self.splits={s:[e for e in self.index['episodes'] if e['split']==s] for s in ('train','val','test')}
    def batch(self,starts,horizon):
        ids=torch.as_tensor(starts,device=self.z.device)[:,None]+torch.arange(horizon+1,device=self.z.device)[None]
        return self.z[ids].float(),self.actions[ids[:,:-1]].reshape(len(starts),horizon,5,25)
@torch.no_grad()
def validate_original(model,data,rank=0,world=1):
    import torch.distributed as dist
    rng=np.random.default_rng(937)
    anchors=[e['start']+int(rng.integers(e['length']-16)) for e in data.splits['val']][rank::world]
    sums=torch.zeros(3,device=model.z_mean.device,dtype=torch.float64)
    for first in range(0,len(anchors),64):
        z,u=data.batch(anchors[first:first+64],16);target=model.normalize_z(z);pred=model.block_rollout(target[:,0],u);n=len(z)
        for i,h in enumerate((4,16)):sums[i]+=(pred[:,h-1]-target[:,h]).square().mean()*n
        sums[2]+=n
    if dist.is_initialized():dist.all_reduce(sums)
    return {'mse_h4':float(sums[0]/sums[2]),'mse_h16':float(sums[1]/sums[2]),'episodes':int(sums[2])}
