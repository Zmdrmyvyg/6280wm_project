"""Frozen-model planning with narrower proposals and closest-approach scoring."""

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


class PathCostPlanningAgent(GoalPlanningAgent):
    """Adapt Team 26's narrower sampling and trajectory-wide goal scoring.

    The presentation does not specify the exact sampling temperature. This
    implementation scales the Gaussian start of the frozen flow sampler and
    selects the path that comes closest to the active goal. A persistence
    window can require proximity over several consecutive predicted blocks.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, temperature=0.5,
                 path_window=1, terminal_weight=0., **kwargs):
        if not isinstance(candidates, int) or not 1 <= candidates <= 32:
            raise ValueError('candidates must be an integer from 1 to 32')
        if not 0. <= temperature <= 1.:
            raise ValueError('temperature must be between 0 and 1')
        if not 0. <= terminal_weight <= 1.:
            raise ValueError('terminal_weight must be between 0 and 1')
        super().__init__(policy_path, device, candidates=candidates, **kwargs)
        if not isinstance(path_window, int) or not 1 <= path_window <= self.generate:
            raise ValueError('path_window must be an integer from 1 to generate')
        if self.n_steps < 1 or self.lag < 0:
            raise ValueError('need at least one sampler step and nonnegative lag')
        self.temperature = temperature
        self.path_window = path_window
        self.terminal_weight = terminal_weight
        if temperature != 1.:
            self._sampler_schedule = self._make_sampler_schedule()

    def _make_sampler_schedule(self):
        # Cache the official Euler schedule. With a lag larger than n_steps,
        # there are idle iterations between action tokens that can be skipped.
        offsets = torch.arange(self.generate, device=self.device) * self.lag
        updates = self.n_steps + (self.generate - 1) * self.lag
        steps = torch.tensor(
            [step for step in range(updates) if self.lag <= self.n_steps or step % self.lag < self.n_steps],
            device=self.device,
        )[:, None]
        current = (1 - (steps - offsets) / self.n_steps).clamp(0, 1)
        following = (1 - (steps + 1 - offsets) / self.n_steps).clamp(0, 1)
        return tuple(zip(current.unbind(), (following - current).unbind()))

    def _propose(self, context):
        if self.temperature == 1.:
            return self.policy.sample(context, self.generate, self.n_steps, self.lag, self.generator)
        shape = (len(context), self.generate, self.policy.cfg.action_dim)
        actions = torch.randn(shape, device=self.device, generator=self.generator) * self.temperature
        for time, delta in self._sampler_schedule:
            velocity = self.policy(context, actions, time.expand(len(context), -1)).float()
            actions = actions + delta[None, :, None] * velocity
        return actions

    def _path_cost(self, prediction, goal):
        distance = (prediction.float() - goal).square().sum(-1)
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        closest = distance.amin(-1)
        return torch.lerp(closest, terminal, self.terminal_weight)

    def _select_candidate(self, blocks, costs):
        return int(costs.argmin())

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        latent = self._encode(frame[None])[0]
        self.frames = (self.frames + [latent])[-self.encoder.cfg.context:]
        normalized = (latent - self.z_mean) / self.z_std
        self.history = (self.history + [normalized])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(latent)]
        if not self.queue:
            n = self.candidates
            padding = [self.history[0]] * (self.policy.cfg.context - len(self.history))
            context = torch.stack(padding + self.history)[None].expand(n, -1, -1)
            blocks = self._propose(context)
            best = 0
            if n > 1:
                past = self.executed[len(self.executed) - len(self.frames) + 1:]
                actions = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                frames = torch.stack(self.frames)[None].expand(n, -1, -1)
                with self._autocast():
                    prediction = self.encoder.rollout(frames, self.encoder.action_encoder(actions), self.generate)
                self.last_distance = self._path_cost(prediction, goal)
                best = self._select_candidate(blocks, self.last_distance)
            raw = blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean
            self.queue = list(np.clip(raw, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        normalized_block = (block.reshape(-1) - self.a_mean) / self.a_std
        self.executed.append(torch.from_numpy(normalized_block).to(self.device))
        return block
