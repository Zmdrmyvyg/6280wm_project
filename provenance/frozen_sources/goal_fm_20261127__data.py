"""Reuse all original cached frames,normalization and policy eligibility."""
import collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from assignment.training.training.policy import LatentData,episode_limits
from model import window_indices


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(16*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def audit(root,policy_info):
    cache=Path(policy_info['args']['cache']);latents=Path(policy_info['latents'])
    index=json.loads((cache/'index.json').read_text())
    stats=json.loads((latents/'latents.json').read_text())
    assert sha(cache/'index.json')==stats['index_sha256']
    assert stats['dim']==768 and len(index['episodes'])==20000
    splits=dict(collections.Counter(e['split'] for e in index['episodes']))
    assert splits==dict(train=15990,val=1991,test=2019)
    assert index['stride']==5 and stats['frames']==index['frames']
    assert stats['encoder_sha256']==policy_info['encoder_sha256']
    np.testing.assert_allclose(stats['mean'],policy_info['z_mean'],atol=0,rtol=0)
    np.testing.assert_allclose(stats['std'],policy_info['z_std'],atol=0,rtol=0)
    np.testing.assert_allclose(np.tile(index['action_mean'],5),policy_info['action_mean'],atol=1e-7,rtol=1e-7)
    np.testing.assert_allclose(np.tile(index['action_std'],5),policy_info['action_std'],atol=1e-7,rtol=1e-7)
    assert all(s>0 and math.isfinite(s) for s in stats['std'])
    files={}
    for path,size in [(latents/'latents.f16',index['frames']*768*2),
                      (cache/'actions.f32',index['frames']*125*4)]:
        assert path.stat().st_size==size
        files[str(path)]=dict(bytes=size,sha256=sha(path))
    goal_path=root/'runs/box_count_mpc_20261125/snapshots/goals.npz'
    assert sha(goal_path)=='806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965'
    with np.load(goal_path) as goals:benchmark=set(map(int,goals['seeds']))
    assert len(benchmark)==300
    offsets=np.arange(1,17)
    cursor=0;eligible=collections.Counter();anchors=collections.Counter()
    for ep,n in zip(index['episodes'],episode_limits(index)):
        s=ep['start'];length=ep['length']
        assert s==cursor and length>1 and 0<=n<length
        cursor+=length
        # Verify both boundary anchors with every possible goal offset in every
        # episode. Intermediate anchors obey the same monotone clipped bounds.
        if n:
            for g in (s,s+n-1):
                endpoints=np.minimum(g+offsets,s+n)
                assert bool(((endpoints>g)&(endpoints<s+length)).all())
                assert bool(((endpoints-g>=1)&(endpoints-g<=16)).all())
        if ep['split'] in ('train','val'):assert ep['scene_seed'] not in benchmark
        if n and (ep['sigma'] or 0)<=.04:
            eligible[ep['split']]+=1;anchors[ep['split']]+=int(n)
    assert cursor==index['frames']
    assert anchors['train']==policy_info['train_anchors']
    assert anchors['val']==policy_info['val_anchors']
    return dict(full_records=20000,splits=splits,eligible_records=dict(eligible),
        eligible_anchors=dict(anchors),max_sigma=.04,context=3,horizon=16,
        exact_old_policy_normalization=True,all_episode_boundaries_checked=True,
        benchmark_scenes_excluded_from_all_training_and_validation=True,frames=index['frames'],
        encoder_sha256=stats['encoder_sha256'],index_sha256=stats['index_sha256'],
        data_files=files,goal_images_used_for_training=False,
        training_goals='Only future images within each original training episode;no benchmark goals/outcomes.',
        eligibility_note='All20k records retained;the original FM low-noise eligibility rule is unchanged.')


class GoalData:
    def __init__(self,cache,latents,device='cuda'):
        self.base=LatentData(cache,latents,'train',3,16,device,.04)
        self.device=device
        index=json.loads((Path(cache)/'index.json').read_text())
        val=[]
        for ep,n in zip(index['episodes'],episode_limits(index)):
            if ep['split']=='val' and n and (ep['sigma'] or 0)<=.04:
                val.append(np.arange(ep['start'],ep['start']+n))
        self.train_anchors=self.base.anchors
        self.val_anchors=torch.from_numpy(np.concatenate(val)).to(device)

    def batch(self,anchors,generator):
        offsets=torch.randint(1,17,(len(anchors),),device=self.device,generator=generator)
        ctx,act,mask,goal,remaining=window_indices(anchors,self.base.first,self.base.limit,3,16,offsets)
        return (self.base.normalize(self.base.z[ctx]),self.base.normalize(self.base.z[goal]),
            remaining,self.base.actions[act].float(),mask)
