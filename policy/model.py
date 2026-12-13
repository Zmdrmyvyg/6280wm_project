"""Goal-conditioned residual input adapter for the frozen-encoder FM policy.

The backbone is warm-started,then trainable. A zero output projection makes
initialization exactly the ordinary policy for every goal and deadline.
This is a new experimental policy architecture,not the original DP recipe.
"""
import torch
from torch import nn


def window_indices(anchors,first,limit,context,horizon,goal_steps):
    """limit is the first excluded action;its image is an allowed endpoint."""
    assert bool((anchors>=first[anchors]).all() and (anchors<limit[anchors]).all())
    assert bool(((goal_steps>=1)&(goal_steps<=horizon)).all())
    back=torch.arange(context-1,-1,-1,device=anchors.device)
    ctx=torch.maximum(anchors[:,None]-back,first[anchors,None])
    actions=anchors[:,None]+torch.arange(horizon,device=anchors.device)
    mask=actions<limit[anchors,None]
    actions=torch.minimum(actions,limit[anchors,None]-1)
    goal=torch.minimum(anchors+goal_steps,limit[anchors])
    remaining=goal-anchors
    return ctx,actions,mask,goal,remaining


class GoalPolicy(nn.Module):
    def __init__(self,backbone,hidden=None):
        super().__init__()
        from common.config import load_config
        hidden=hidden or load_config("policy")["architecture"]["goal_adapter_hidden"]
        self.backbone=backbone
        self.cfg=backbone.cfg
        self.adapter=nn.Sequential(nn.Linear(self.cfg.latent_dim+1,hidden),nn.SiLU(),
            nn.Linear(hidden,self.cfg.latent_dim))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def conditioned_context(self,z,goal,remaining):
        assert goal.shape==(len(z),self.cfg.latent_dim)
        assert remaining.shape==(len(z),)
        inputs=torch.cat([goal-z[:,-1],remaining[:,None].to(z.dtype)/self.cfg.horizon],-1)
        return z+self.adapter(inputs)[:,None]

    def forward(self,z,goal,remaining,x,t):
        return self.backbone(self.conditioned_context(z,goal,remaining),x,t)

    def loss(self,z,goal,remaining,actions,mask,generator=None):
        # Reuse exactly the course FM noise process,masked velocity MSE and RNG.
        return self.backbone.loss(self.conditioned_context(z,goal,remaining),actions,mask,generator)

    @torch.no_grad()
    def sample(self,z,goal,remaining,horizon=None,n_steps=10,lag=0,generator=None,noise=1.):
        return self.backbone.sample(self.conditioned_context(z,goal,remaining),
            horizon,n_steps,lag,generator,noise)
