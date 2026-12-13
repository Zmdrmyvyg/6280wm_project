"""New goal policy with the prior best cohort's Fourier/wrist controller.

Policy-only remains an independently scored baseline. Only image observations
and unchanged supplied goal images enter this controller;no simulator labels.
"""
import importlib.util,json,os,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

from policy.agent import Agent as GoalOnlyAgent,planning_clock
from world_model.model import load_fourier
from world_model.count_readout import load as load_count
from planner.wrist_math import wrist_feedback
from planner import base as baseline



class BoundGoalPolicy(nn.Module):
    """Preserve the ordinary proposal API while explicitly binding the goal."""
    def __init__(self,model,noise=1.):
        super().__init__();self.model=model;self.cfg=model.cfg;self.noise=noise;self.clear()

    def clear(self):self.goal=self.remaining=None

    def bind(self,goal,remaining):
        self.goal=goal
        self.remaining=torch.tensor([remaining],device=goal.device)

    @torch.no_grad()
    def sample(self,context,steps=None,n_steps=10,lag=0,generator=None):
        if self.goal is None:raise RuntimeError('Bind the current official goal before sampling')
        return self.model.sample(context,self.goal.expand(len(context),-1),
            self.remaining.expand(len(context)),steps,n_steps,lag,generator,self.noise)


class Agent(baseline.Agent):
    def __init__(self,run,variant,device="cuda",noise=1.):
        """noise: standard deviation of the noise every policy sample starts from (training: 1)."""
        self.run=Path(run);self.variant=variant;snap=self.run/'checkpoints'
        # Compose the already checked goal-policy runtime;reuse its exact native
        # input,normalization,precision and generator contract.
        policy=GoalOnlyAgent(snap/'policy.pt',snap/'encoder.pt',device=device,noise=noise)
        for name in ('encoder','info','device','_device_type','_amp_dtype','z_mean','z_std',
                     'a_mean','a_std','generator','generate','execute','n_steps','lag'):
            setattr(self,name,getattr(policy,name))
        self.policy=BoundGoalPolicy(policy.policy,noise).eval().requires_grad_(False)
        self.fm,_=load_fourier(snap/'wm.pt',device=device);self.count_head,info=load_count(snap/'count.pt',device=device)
        for key in ('z_mean','z_std'):
            torch.testing.assert_close(getattr(self.fm,key),getattr(self,key),atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(info[key].to(device),getattr(self.fm,key),atol=1e-6,rtol=1e-6)
        for key,value in [('a_mean',self.a_mean),('a_std',self.a_std)]:
            expected=getattr(self.fm,key)[None].expand(5,-1)
            torch.testing.assert_close(torch.as_tensor(value,device=self.device).reshape(5,25),expected,atol=1e-6,rtol=1e-6)
        # WM goals:the pinned cache by scene seed if present,else the goal frames encoded on reset
        cache=self.run/'checkpoints/goal_latents.pt'
        self.goal_cache=torch.load(cache,map_location='cpu',weights_only=False) if cache.exists() else None
        self.extra_generator=torch.Generator(device=self.device);self.search_generator=torch.Generator(device=self.device)
        self.diag_path=None;self.reset()

    def reset(self,goal_frames=None,init_frame=None,seed=None):
        cached=self.goal_cache is not None
        baseline.Agent.reset(self,goal_frames if cached else None,init_frame,seed)
        self.policy.clear();self.policy_goals=None
        if goal_frames is not None:
            # Policy goals use precisely its policy-only online encode path.
            # WM goals retain the separately pinned original WM goal cache,if any.
            self.policy_goals=GoalOnlyAgent.encode(self,np.asarray(goal_frames))
            if not cached:self.goals=self.policy_goals
            assert len(self.policy_goals)==len(self.goals)

    @torch.no_grad()
    def anchor(self,frame):
        if self.policy_goals is None:raise RuntimeError('Reset with original goals before planning')
        self.index,remaining=planning_clock(self.observation,len(self.policy_goals))
        self.policy.bind(self.policy_goals[self.index][None],remaining)
        return baseline.Agent.anchor(self,frame)

    @torch.no_grad()
    def step(self,frame):
        z,context,full=self.anchor(frame)
        self.index,horizon=planning_clock(self.observation,len(self.goals))
        goal=self.goals[self.index];anchor=full[:horizon]
        self.last_horizon_blocks=horizon
        residual=torch.zeros(15,device=self.device)
        if self.variant=='anchor':chosen=anchor
        elif self.variant in baseline.VARIANTS:chosen,residual=self.refine(z,goal,anchor)
        else:raise ValueError(self.variant)
        error=None if self.previous_prediction is None else float((z-self.previous_prediction).square().mean())
        self.previous_prediction=self.fm.terminal(z,chosen[0])
        if self.variant=='sqp_tvlqr':self.feedback=wrist_feedback(self.fm,z,chosen)
        # The existing trust region bounds episode-cumulative added wrist
        # commands;it does not claim a bound on realized physical displacement.
        prefixes=self.wrist_offset[None]+((chosen[0,:,:3]-anchor[0,:,:3])*baseline.CFG['native_wrist_command_scale_m']).cumsum(0)
        assert float(prefixes.abs().max())<=baseline.BUDGET_M+1e-7
        assert torch.equal(chosen[...,3:],anchor[...,3:])
        self.wrist_offset=prefixes[-1].clone().clamp(-baseline.BUDGET_M,baseline.BUDGET_M)
        changed=bool((chosen[0]-anchor[0]).abs().max()>1e-7);self.interventions+=changed
        if self.diag_path is not None:
            row=dict(observation=self.observation,goal_index=self.index,planning_horizon_s=horizon*.5,
                intervened=changed,prediction_mse_0_5s=error,
                prefix_wrist_command_offset_max_m=float(prefixes.abs().max()),
                correction_max=float(residual.abs().max()),observed_count_estimate=float(self.count_head.expected_count(z)))
            with self.diag_path.open('a') as f:f.write(json.dumps(row)+'\n')
        self.observation+=1
        return chosen[0].cpu().numpy().astype(np.float32)
