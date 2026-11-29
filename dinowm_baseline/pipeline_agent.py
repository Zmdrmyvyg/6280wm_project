"""The teammate's agents (6280wm_project) with our DINO-WM in place of her world model.

Her policy, count head, planner and configuration are used as they are. Three things differ,
because only policy.pt and count.pt of her run are published:

  encoder        her module, loaded with the public facebook/dinov2-small weights
                 (the same build_encoder that produced the training latents)
  goal latents   the scene's goal frames encoded on reset, instead of her goal_latents.pt
  world model    DinoWM below, instead of her Fourier dynamics (wm.pt)

BasePolicyAgent runs a plain flow-matching policy trained here with her policy.train_base;
PlannerAgent(policy=...) plans around that policy instead of her goal policy.

Import after putting the 6280wm_project checkout on sys.path (see evaluate_pipeline.py).
"""
from pathlib import Path

import numpy as np
import torch

from common.config import load_config
from common.torch_utils import amp_dtype
from planner.controller import Agent as HerPlanner, BoundGoalPolicy
from policy.agent import Agent as HerPolicyAgent
from policy.backbone import DFPolicy, PolicyConfig, load_policy
from policy.base_agent import LatentPolicyAgent as HerBasePolicyAgent
from policy.model import GoalPolicy
from world_model.count_readout import load as load_count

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


class PolicyAgent(HerPolicyAgent):
    """Her policy-only agent; __init__ repeats hers except for where the encoder comes from."""

    def __init__(self, repo, device='cuda'):
        blob = torch.load(Path(repo)/'checkpoints/policy.pt', map_location='cpu', weights_only=True)
        if blob['kind'] != 'goal_conditioned_fm':
            raise ValueError('Wrong policy architecture')
        self.info = blob['info']
        self.policy = GoalPolicy(DFPolicy(PolicyConfig(**blob['config']))).to(device)
        self.policy.load_state_dict(blob['state_dict'], strict=True)
        self.policy.eval().requires_grad_(False)
        _runtime(self, repo, device)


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
        self.reset()

    def reset(self):
        self.frames, self.blocks = [], []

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


class UnboundPolicy:
    """A plain policy behind BoundGoalPolicy's interface: the goal her planner binds is unused."""

    def __init__(self, model):
        self.cfg, self.sample = model.cfg, model.sample

    def clear(self):
        pass

    def bind(self, goal, remaining):
        pass


class PlannerAgent(HerPlanner):
    """Her planner agent (variant 'cem') on a DinoWM; __init__ repeats hers except for the
    encoder, the goal latents and the world model. With `policy` (a policy.train_base
    checkpoint) it plans around that plain policy instead of her goal policy."""

    def __init__(self, repo, variant, world_model, device='cuda', policy=None):
        if variant != 'cem':
            raise ValueError('sqp and sqp_tvlqr use the closed-form derivatives of her Fourier model')
        self.run, self.variant = Path(repo), variant
        agent = BasePolicyAgent(repo, policy, device) if policy else PolicyAgent(repo, device)
        for name in ('encoder', 'info', 'device', '_device_type', '_amp_dtype', 'z_mean', 'z_std',
                     'a_mean', 'a_std', 'generator', 'generate', 'execute', 'n_steps', 'lag'):
            setattr(self, name, getattr(agent, name))
        self.policy = (UnboundPolicy(agent.policy) if policy
                       else BoundGoalPolicy(agent.policy).eval().requires_grad_(False))
        self.fm = DinoWM(world_model, device)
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
        self.fm.reset()

    def step(self, frame):
        action = super().step(frame)
        self.fm.record(self.history[-1], action)
        return action
