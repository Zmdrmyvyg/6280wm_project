"""Frozen goal-conditioned policy-only runtime;native course action bridge."""
import hashlib,os,sys
from pathlib import Path
import numpy as np
import torch
from policy.base_agent import LatentPolicyAgent
from policy.backbone import DFPolicy,PolicyConfig
from common.torch_utils import amp_dtype
from world_model.encoder import FrozenVisual

from policy.model import GoalPolicy
from common.config import load_config


def planning_clock(observation,goal_count):
    if not 0<=observation<359 or goal_count<1:raise ValueError('Invalid official episode clock')
    cfg=load_config("evaluation");hold=cfg["goal_hold_blocks"]
    index=min(observation//hold,goal_count-1)
    deadline=359 if index==goal_count-1 else (index+1)*hold
    return index,min(cfg["max_prediction_blocks"],deadline-observation)


class Agent(LatentPolicyAgent):
    def __init__(self,policy_path,encoder_path,device='cuda',noise=1.):
        """noise: standard deviation of the noise each sample starts from (training: 1)."""
        self.noise=noise
        blob=torch.load(policy_path,map_location='cpu',weights_only=False)
        if blob['kind']!='goal_conditioned_fm':raise ValueError('Wrong policy architecture')
        self.info=blob['info']
        self.policy=GoalPolicy(DFPolicy(PolicyConfig(**blob['config']))).to(device)
        self.policy.load_state_dict(blob['state_dict'],strict=True)
        self.policy.eval().requires_grad_(False)
        assert hashlib.sha256(Path(encoder_path).read_bytes()).hexdigest()==self.info['encoder_sha256']
        self.encoder=FrozenVisual(encoder_path,device).eval().requires_grad_(False)
        assert self.encoder.dim==self.policy.cfg.latent_dim==768
        self.device=str(device);self._device_type=torch.device(device).type;self._amp_dtype=amp_dtype()
        self.z_mean=torch.tensor(self.info['z_mean'],device=device)
        self.z_std=torch.tensor(self.info['z_std'],device=device)
        self.a_mean=np.asarray(self.info['action_mean'],np.float32)
        self.a_std=np.asarray(self.info['action_std'],np.float32)
        cfg=load_config("policy")["sampling"]
        self.generate=cfg["generate_blocks"];self.execute=cfg["execute_blocks"];self.n_steps=cfg["euler_steps"];self.lag=cfg["lag"]
        self.generator=torch.Generator(device=device)
        self.reset(seed=0)

    @torch.no_grad()
    def encode(self,frames):
        x=torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:,None]
        with self._autocast():raw=self.encoder.encode(x)[:,0].float()
        return (raw-self.z_mean)/self.z_std

    def reset(self,goal_frames=None,init_frame=None,seed=None):
        if isinstance(goal_frames,(int,np.integer)):
            raise ValueError('Goal-conditioned policy requires official goal frames;use evaluation kind=goal')
        super().reset(seed)
        self.observation=0;self.index=0;self.goals=None
        if goal_frames is not None:
            if not len(goal_frames):raise ValueError('Empty original goal sequence')
            self.goals=self.encode(np.asarray(goal_frames))

    @torch.no_grad()
    def step(self,frame):
        if self.goals is None:raise RuntimeError('Reset with original goal frames before stepping')
        z=self.encode(np.asarray(frame)[None])[0]
        self.history=(self.history+[z])[-self.policy.cfg.context:]
        context=[self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
        self.index,remaining=planning_clock(self.observation,len(self.goals))
        blocks=self.policy.sample(torch.stack(context)[None],self.goals[self.index][None],
            torch.tensor([remaining],device=self.device),self.generate,self.n_steps,self.lag,self.generator,self.noise)
        raw=np.clip(blocks[0,:1].cpu().numpy()*self.a_std+self.a_mean,-1,1).reshape(5,25)
        self.observation+=1
        return raw.astype(np.float32)
