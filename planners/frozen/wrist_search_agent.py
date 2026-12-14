"""Policy-anchored wrist search using only the frozen course models."""

from math import isfinite

import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


WRIST_CHANNELS = 3
WRIST_COMMAND_SCALE_M = 0.015


class WristSearchPlanningAgent(GoalPlanningAgent):
    """Rescore limited first-block wrist corrections around top policy anchors.

    The training track's native-control trust region transfers to the course
    model. The rollout and score use the released JEPA and its goal latents.
    An anchor is scored once, then kept as a fallback with zero correction.
    """

    def __init__(self, policy_path, device='cuda', *, candidates=32, anchors=16,
                 wrist_budget_m=0.002, radius_std=0.2, proposal_std=0.05,
                 residual_weight=1., execute=1, seed=0, **kwargs):
        if not isinstance(candidates, int) or not 2 <= candidates <= 32:
            raise ValueError('candidates must be an integer from 2 to 32')
        if not isinstance(anchors, int) or not 1 <= anchors < candidates:
            raise ValueError('anchors must be positive and fewer than candidates')
        if not all(isfinite(value) and value > 0 for value in (wrist_budget_m, radius_std, proposal_std)):
            raise ValueError('wrist budget, radius and proposal deviation must be finite and positive')
        if not isfinite(residual_weight) or residual_weight < 0:
            raise ValueError('residual_weight must be finite and nonnegative')
        if execute != 1:
            raise ValueError('wrist search requires execute=1')

        self._wrist_generator = torch.Generator(device)
        self._seed_wrist(seed)
        super().__init__(policy_path, device, candidates=candidates, execute=execute, seed=seed, **kwargs)
        self.anchors = anchors
        self.wrist_budget_m = wrist_budget_m
        self.radius_std = radius_std
        self.proposal_std = proposal_std
        self.residual_weight = residual_weight
        self._action_mean = torch.as_tensor(self.a_mean, device=device)
        self._action_std = torch.as_tensor(self.a_std, device=device)
        self._wrist_std = self._action_std.reshape(STRIDE, RAW_ACTION_DIM)[:, :WRIST_CHANNELS].clamp_min(0.01)

    def _seed_wrist(self, seed):
        self._wrist_generator.manual_seed((int(seed) % (1 << 64)) ^ 0x3C79AC492BA7B653)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        if seed is not None:
            self._seed_wrist(seed)
        self._wrist_offset_m = torch.zeros(WRIST_CHANNELS, device=self.device)
        self._wrist_selected = 0

    def _rollout_cost(self, raw_plans, goal):
        count = raw_plans.size(0)
        blocks = (raw_plans.flatten(2) - self._action_mean) / self._action_std
        past = self.executed[len(self.executed) - len(self.frames) + 1:]
        if past:
            blocks = torch.cat([torch.stack(past)[None].expand(count, -1, -1), blocks], dim=1)
        frames = torch.stack(self.frames)[None].expand(count, -1, -1)
        with self._autocast():
            predictions = self.encoder.rollout(frames, self.encoder.action_encoder(blocks), self.generate)
        distances = (predictions[:, -1].float() - goal).square().mean(-1)
        return distances.masked_fill(~distances.isfinite(), torch.inf)

    def _wrist_variants(self, anchors, anchor_cost):
        count = self.candidates - self.anchors
        elite_count = min(2, len(anchors), count)
        elite = anchor_cost.topk(elite_count, largest=False).indices
        parent = elite[torch.arange(count, device=self.device) % elite_count]
        variants = anchors[parent]
        wrist = variants[:, 0, :, :WRIST_CHANNELS]
        residual = torch.randn(wrist.shape, device=self.device, generator=self._wrist_generator)
        delta = (residual * self.proposal_std).clamp(-self.radius_std, self.radius_std) * self._wrist_std
        running = self._wrist_offset_m[None].expand(count, -1).clone()
        for control in range(STRIDE):
            xyz = wrist[:, control]
            lower = torch.maximum((-self.wrist_budget_m - running) / WRIST_COMMAND_SCALE_M, -1 - xyz)
            upper = torch.minimum((self.wrist_budget_m - running) / WRIST_COMMAND_SCALE_M, 1 - xyz)
            delta[:, control] = delta[:, control].clamp(lower, upper)
            running += delta[:, control] * WRIST_COMMAND_SCALE_M
        wrist.add_(delta)
        penalty = (delta / self._wrist_std).square().sum(dim=(1, 2)) / (STRIDE * RAW_ACTION_DIM)
        return variants, running, penalty

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        latent = self._encode(frame[None])[0]
        self.frames = (self.frames + [latent])[-self.encoder.cfg.context:]
        normalized = (latent - self.z_mean) / self.z_std
        self.history = (self.history + [normalized])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(latent)]
        padding = [self.history[0]] * (self.policy.cfg.context - len(self.history))
        context = torch.stack(padding + self.history)[None].expand(self.anchors, -1, -1)
        blocks = self.policy.sample(context, self.generate, self.n_steps, self.lag, self.generator)
        anchors = (blocks * self._action_std + self._action_mean).clamp(-1, 1)
        anchors = anchors.reshape(self.anchors, self.generate, STRIDE, RAW_ACTION_DIM)
        anchor_cost = self._rollout_cost(anchors, goal)
        variants, offsets, penalty = self._wrist_variants(anchors, anchor_cost)
        variant_cost = self._rollout_cost(variants, goal) + self.residual_weight * penalty
        self.last_distance = torch.cat([anchor_cost, variant_cost])
        best = int(self.last_distance.argmin())
        if best < self.anchors:
            chosen = anchors[best, 0]
        else:
            variant = best - self.anchors
            chosen = variants[variant, 0]
            self._wrist_offset_m = offsets[variant].clamp(-self.wrist_budget_m, self.wrist_budget_m)
            self._wrist_selected += 1
        normalized_block = (chosen.flatten() - self._action_mean) / self._action_std
        self.executed.append(normalized_block)
        return chosen.cpu().numpy()

    def episode_diagnostics(self):
        return {'wrist_search_selected': self._wrist_selected}
