"""The teammate's agents (6280wm_project) with our DINO-WM in place of her world model.

Her policy, count head, planner and configuration are used as they are. Three things differ:

  encoder        her module, loaded with the public facebook/dinov2-small weights
                 (the same build_encoder that produced the training latents)
  goal latents   the scene's goal frames encoded on reset; her goal_latents.pt is not published
  world model    DinoWM below, or her Fourier dynamics (checkpoints/wm.pt) for reference

BasePolicyAgent runs a plain flow-matching policy trained here with her policy.train_base;
PlannerAgent(policy=...) plans around that policy instead of her goal policy.

Import after putting the 6280wm_project checkout on sys.path (see evaluate_pipeline.py).
"""
from pathlib import Path

import numpy as np
import torch

from common.config import load_config
from common.torch_utils import amp_dtype
from planner import base as her_planner_base
from planner.controller import Agent as HerPlanner, BoundGoalPolicy
from planner.wrist_math import terminal_wrist_jacobian
from policy.agent import Agent as HerPolicyAgent, planning_clock
from policy.backbone import DFPolicy, PolicyConfig, load_policy
from policy.base_agent import LatentPolicyAgent as HerBasePolicyAgent
from policy.model import GoalPolicy
from world_model.count_readout import load as load_count
from world_model.model import StackFourier

from dinowm_baseline.encode_cls import DIM, build_encoder
from dinowm_baseline.train_cls import ACTION_DIM, ClsDinoWM


class PublicEncoder(torch.nn.Module):
    """Same interface as her FrozenVisual."""

    def __init__(self, repo, device):
        super().__init__()
        self.backbone, self.dim = build_encoder(repo, device), DIM

    def encode(self, x):
        return self.backbone(x.flatten(0, 1)).reshape(x.shape[0], x.shape[1], self.dim)


def _runtime(agent, repo, device):
    """What her agents set up once the policy is loaded; only the encoder's source differs."""
    agent.encoder = PublicEncoder(repo, device)
    agent.device, agent._device_type, agent._amp_dtype = str(device), torch.device(device).type, amp_dtype()
    agent.z_mean = torch.tensor(agent.info['z_mean'], device=device)
    agent.z_std = torch.tensor(agent.info['z_std'], device=device)
    agent.a_mean = np.asarray(agent.info['action_mean'], np.float32)
    agent.a_std = np.asarray(agent.info['action_std'], np.float32)
    cfg = load_config('policy')['sampling']
    agent.generate, agent.execute = cfg['generate_blocks'], cfg['execute_blocks']
    agent.n_steps, agent.lag = cfg['euler_steps'], cfg['lag']
    agent.generator = torch.Generator(device=device)
    agent.reset(seed=0)


def scaled_sample(net, scale, z, steps=None, n_steps=10, lag=0, generator=None, plain=None, guidance=1.):
    """Her DFPolicy.sample, starting from noise of standard deviation `scale` instead of 1. With
    `plain` (the context without the goal) the velocity is plain + guidance*(with goal - plain)."""
    h = steps or net.cfg.horizon
    x = scale*torch.randn(len(z), h, net.cfg.action_dim, device=z.device, generator=generator)
    offset = torch.arange(h, device=z.device)*lag
    for s in range(n_steps+(h-1)*lag):
        t_now = (1-(s-offset)/n_steps).clamp(0, 1)
        t_next = (1-(s+1-offset)/n_steps).clamp(0, 1)
        if not (t_now > t_next).any():
            continue
        v = net(z, x, t_now.expand(len(z), h)).float()
        if plain is not None:
            u = net(plain, x, t_now.expand(len(z), h)).float()
            v = u+guidance*(v-u)
        x = x+(t_next-t_now)[None, :, None]*v
    return x


class PolicyAgent(HerPolicyAgent):
    """Her policy-only agent; __init__ repeats hers except for where the encoder comes from.
    `path` is a goal policy in the format of her checkpoints/policy.pt (default: that file).
    `noise` scales the noise the samples start from; with `execute` > 1 the first `execute`
    blocks of each sample are run before the next (hers: 1, 1). `steps`: Euler steps per sample
    (hers 10). `guidance` > 1 strengthens the goal: her goal adapter adds a residual to the
    context, and the velocity without it is extrapolated towards the one with it. `smooth` > 1
    executes the mean of the blocks the last `smooth` samples planned for this step."""

    def __init__(self, repo, device='cuda', path=None, noise=1., execute=1, steps=None, guidance=1., smooth=1):
        if execute > 1 and smooth > 1:
            raise ValueError('execute and smooth do not combine')
        blob = torch.load(path or Path(repo)/'checkpoints/policy.pt', map_location='cpu', weights_only=True)
        if blob['kind'] != 'goal_conditioned_fm':
            raise ValueError('Wrong policy architecture')
        self.info = blob['info']
        self.policy = GoalPolicy(DFPolicy(PolicyConfig(**blob['config']))).to(device)
        self.policy.load_state_dict(blob['state_dict'], strict=True)
        self.policy.eval().requires_grad_(False)
        _runtime(self, repo, device)
        self.blocks, self.smooth, self.noise = execute, smooth, noise  # her step passes noise on
        self.n_steps = steps or self.n_steps
        policy, backbone = self.policy, self.policy.backbone
        if guidance != 1:
            def guided(z, goal, remaining, horizon=None, n_steps=10, lag=0, generator=None, noise=1.):
                return scaled_sample(backbone, noise, policy.conditioned_context(z, goal, remaining),
                                     horizon, n_steps, lag, generator, z, guidance)
            policy.sample = guided
        elif noise != 1:  # her planners' samples do not pass noise on: fix it on the backbone
            sample = backbone.sample
            backbone.sample = lambda z, steps=None, n_steps=10, lag=0, generator=None, noise=None: sample(
                z, steps, n_steps, lag, generator, self.noise)
        if execute > 1 or smooth > 1:
            sample = policy.sample

            def kept(*args, **kwargs):  # her step uses the first block only; keep the sample
                self.sampled = sample(*args, **kwargs)
                return self.sampled
            policy.sample = kept

    def reset(self, *args, **kwargs):
        self.recent = []  # smooth: the last samples, newest first
        return super().reset(*args, **kwargs)

    @torch.no_grad()
    def step(self, frame):
        if self.smooth > 1:
            super().step(frame)
            self.recent = ([self.sampled[0]]+self.recent)[:self.smooth]
            block = torch.stack([s[i] for i, s in enumerate(self.recent)]).mean(0).cpu().numpy()
            return np.clip(block*self.a_std+self.a_mean, -1, 1).reshape(5, 25).astype(np.float32)
        if self.blocks == 1:
            return super().step(frame)
        if not self.queue:
            block = super().step(frame)
            rest = self.sampled[0, 1:self.blocks].cpu().numpy()*self.a_std+self.a_mean
            self.queue = list(np.clip(rest, -1, 1).reshape(-1, 5, 25).astype(np.float32))
            return block
        z = self.encode(np.asarray(frame)[None])[0]  # the frame still enters the context
        self.history = (self.history+[z])[-self.policy.cfg.context:]
        self.observation += 1
        return self.queue.pop(0)


class BasePolicyAgent(HerBasePolicyAgent):
    """Her agent for the plain flow-matching policy (policy.train_base: no goal input), sampled
    with the same settings as her goal policy."""

    def __init__(self, repo, policy, device='cuda'):
        self.policy, self.info = load_policy(policy, device)  # our own checkpoint
        self.policy.requires_grad_(False)
        _runtime(self, repo, device)


class DinoWM:
    """A trained ClsDinoWM behind the interface her planner expects from its world model.

    Her Fourier model predicts from the current latent alone. DINO-WM also conditions on the
    previous frames, so those and the blocks executed between them are kept here (record) and
    prepended to every rollout.
    """

    def __init__(self, path, device='cuda'):
        blob = torch.load(path, map_location='cpu', weights_only=True)
        self.model = ClsDinoWM(**blob['config']).to(device).eval().requires_grad_(False)
        self.model.load_state_dict(blob['state_dict'])
        stats = {k: v.to(device) for k, v in blob['stats'].items()}
        self.z_mean, self.z_std = stats['z_mean'], stats['z_std']
        self.block_mean, self.block_std = stats['action_mean'], stats['action_std']
        self.a_mean, self.a_std = self.block_mean[:25], self.block_std[:25]  # per control, as hers
        self.dynamics = self  # her SQP passes model.dynamics and model.controls(native) to terminal_jacobian
        self.reset()

    def reset(self):
        self.frames, self.blocks = [], []

    def controls(self, native):
        return native

    def blocks_of(self, native):
        """(..., 5n, 25) raw controls -> (..., n, 125) normalized action blocks."""
        return (native.reshape(*native.shape[:-2], -1, ACTION_DIM)-self.block_mean)/self.block_std

    def record(self, z, block):
        """Call once per executed step with that step's latent and its (5, 25) raw controls."""
        keep = self.model.history-1
        block = self.blocks_of(torch.as_tensor(block, device=z.device))[0]
        self.frames, self.blocks = (self.frames+[z])[-keep:], (self.blocks+[block])[-keep:]

    @torch.no_grad()
    def terminal(self, z, native):
        """Latent after executing `native` (..., 5n, 25) from the current latent z (..., 768)."""
        single = z.ndim == 1
        if single:
            z, native = z[None], native[None]
        n = len(z)
        context, past = z[:, None], z.new_zeros(n, 0, ACTION_DIM)
        if self.frames:
            context = torch.cat([torch.stack(self.frames)[None].expand(n, -1, -1), context], 1)
            past = torch.stack(self.blocks)[None].expand(n, -1, -1)
        end = self.model.rollout(context, past, self.blocks_of(native))[:, -1]
        return end[0] if single else end


def terminal_jacobian(dynamics, z, controls):
    """The final latent and its Jacobian in the 15 wrist coordinates of the first block, in her
    normalized units, as her SQP needs them. Her Fourier model has both in closed form
    (planner.wrist_math); for DINO-WM the Jacobian is taken by forward-mode differentiation."""
    if not isinstance(dynamics, DinoWM):
        return terminal_wrist_jacobian(dynamics, z, controls)

    def final(wrist):
        shift = torch.cat([wrist.reshape(5, 3)*dynamics.a_std[:3], z.new_zeros(5, 22)], 1)
        end = dynamics.terminal(z, torch.cat([controls[:5]+shift, controls[5:]]))
        return end, end

    # PyTorch's fused attention kernels have no forward-mode rule; its plain implementation does
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        jacobian, end = torch.func.jacfwd(final, has_aux=True)(z.new_zeros(15))
    return end, jacobian


her_planner_base.terminal_jacobian = terminal_jacobian  # where her Agent.quadratic looks it up


class UnboundPolicy:
    """A plain policy behind BoundGoalPolicy's interface: the goal her planner binds is unused."""

    def __init__(self, model):
        self.cfg, self.sample = model.cfg, model.sample

    def clear(self):
        pass

    def bind(self, goal, remaining):
        pass


def load_fourier(path, device):
    """Her world_model.model.load_fourier, reading the file as plain tensors."""
    blob = torch.load(path, map_location='cpu', weights_only=True)
    state = blob['state_dict']
    model = StackFourier(blob['config'], *[state[k] for k in ('z_mean', 'z_std', 'a_mean', 'a_std')])
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)


class PlannerAgent(HerPlanner):
    """Her planner agent; __init__ repeats hers except for the encoder, the goal latents and
    the world model: a DinoWM from `world_model`, or without it her Fourier checkpoints/wm.pt.
    With `policy` (a policy.train_base checkpoint) it plans around that plain policy instead
    of her goal policy, or with `goal_policy` around another goal policy; `noise` as in
    PolicyAgent (all policy samples of the planner). Besides her variants (cem, sqp, sqp_tvlqr)
    there is `rank`, see below."""

    def __init__(self, repo, variant, world_model=None, device='cuda', policy=None, candidates=16, keep=False,
                 goal_policy=None, noise=1.):
        if variant == 'sqp_tvlqr' and world_model:
            raise ValueError('sqp_tvlqr linearizes her Fourier model in closed form at every step')
        if policy and noise != 1:
            raise ValueError('noise is for her goal policy')
        self.run, self.variant, self.candidates, self.keep = Path(repo), variant, candidates, keep
        agent = BasePolicyAgent(repo, policy, device) if policy else PolicyAgent(repo, device, goal_policy, noise)
        for name in ('encoder', 'info', 'device', '_device_type', '_amp_dtype', 'z_mean', 'z_std',
                     'a_mean', 'a_std', 'generator', 'generate', 'execute', 'n_steps', 'lag'):
            setattr(self, name, getattr(agent, name))
        self.policy = (UnboundPolicy(agent.policy) if policy
                       else BoundGoalPolicy(agent.policy).eval().requires_grad_(False))
        self.fm = (DinoWM(world_model, device) if world_model
                   else load_fourier(self.run/'checkpoints/wm.pt', device))
        self.count_head, info = load_count(self.run/'checkpoints/count.pt', device=device)
        for key in ('z_mean', 'z_std'):
            torch.testing.assert_close(info[key].to(device), getattr(self, key), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(getattr(self.fm, key), getattr(self, key), atol=1e-6, rtol=1e-6)
        self.extra_generator = torch.Generator(device=self.device)
        self.search_generator = torch.Generator(device=self.device)
        self.diag_path = None
        self.reset()

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None:
            goals = HerPolicyAgent.encode(self, np.asarray(goal_frames))
            self.goal_cache = {'scenes': {int(self.scene_seed): {'goals': goals}}}
        super().reset(goal_frames, init_frame, seed)
        self.kept, self.reused = None, 0
        if isinstance(self.fm, DinoWM):
            self.fm.reset()

    def step(self, frame):
        action = self.rank(frame) if self.variant == 'rank' else super().step(frame)
        if isinstance(self.fm, DinoWM):
            self.fm.record(self.history[-1], action)
        return action

    @torch.no_grad()
    def rank(self, frame):
        """The course planner's rule, as in the `rank` branch of her planner/base.py but with
        the goal bound and the horizon clocked as in her controller: of `candidates` policy
        samples, execute the one whose predicted final latent is closest to the current goal
        image. With `keep` (the team's planning-track planner) the previous winner competes
        too, moved on by the block just executed and ended with a zero block, which holds
        every target; it can win 15 decisions in a row, then only fresh samples compete."""
        z, context, anchor = self.anchor(frame)
        self.index, horizon = planning_clock(self.observation, len(self.goals))
        n = self.candidates
        extra = self.policy.sample(context.expand(n-1, -1, -1), 16, 10, 0, self.extra_generator)
        mean, std = (torch.as_tensor(a, device=self.device) for a in (self.a_mean, self.a_std))
        proposals = torch.cat([anchor[None], (extra*std+mean).clamp(-1, 1).reshape(n-1, 16, 5, 25)])
        if self.kept is not None:
            proposals = torch.cat([proposals, self.kept[None]])
        end = self.fm.terminal(z.expand(len(proposals), -1), proposals[:, :horizon].flatten(1, 2))
        scores = (end-self.goals[self.index]).square().mean(-1)
        best = int(scores.argmin()) if torch.isfinite(scores).all() else 0
        if self.keep:
            self.reused = self.reused+1 if best == n else 0
            moved = torch.cat([proposals[best, 1:], torch.zeros_like(proposals[best, :1])])
            self.kept = moved if self.reused < 15 else None
        self.observation += 1
        return proposals[best, 0].cpu().numpy().astype(np.float32)
