"""Refine promising frozen-policy proposals in their initial noise space."""

from contextlib import nullcontext
import math

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.path_cost_agent import PathCostPlanningAgent


class EliteNoisePlanningAgent(PathCostPlanningAgent):
    """Search around the best initial noises within one fixed proposal budget.

    Following Team 24, keep the first batch of policy-generated trajectories,
    and generate a second batch from noisy copies of the best initial noises.
    Score both batches from the same real observation history. The winner's
    action blocks come directly from the frozen policy's flow sampler.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 elite_count=4, refine_noise=.30, temperature=.50, policy_amp=False,
                 consensus_top=1, **kwargs):
        if not isinstance(candidates, int) or not 1 <= candidates <= 32:
            raise ValueError('candidates must be an integer from 1 to 32')
        if initial_candidates is None:
            initial_candidates = (candidates + 1) // 2
        if not isinstance(initial_candidates, int) or not 1 <= initial_candidates <= candidates:
            raise ValueError('initial_candidates must be an integer from 1 to candidates')
        if not isinstance(elite_count, int) or elite_count < 1:
            raise ValueError('elite_count must be a positive integer')
        if not 0. < refine_noise <= 1.:
            raise ValueError('refine_noise must be greater than zero and at most one')
        if not isinstance(consensus_top, int) or not 1 <= consensus_top <= candidates:
            raise ValueError('consensus_top must be an integer from 1 to candidates')
        super().__init__(policy_path, device, candidates=candidates, temperature=temperature, **kwargs)
        if temperature == 1.:
            self._sampler_schedule = self._make_sampler_schedule()
        self.initial_candidates = initial_candidates
        self.elite_count = min(elite_count, initial_candidates)
        self.refine_noise = refine_noise
        self.anchor_weight = math.sqrt(1. - refine_noise ** 2)
        self.policy_amp = policy_amp
        self.consensus_top = consensus_top
        self._action_mean = torch.as_tensor(self.a_mean, device=self.device)
        self._action_std = torch.as_tensor(self.a_std, device=self.device)

    def _noise(self, count):
        shape = (count, self.generate, self.policy.cfg.action_dim)
        return torch.randn(shape, device=self.device, generator=self.generator) * self.temperature

    def _decode(self, noise, context):
        count = len(noise)
        context = context[None].expand(count, -1, -1)
        blocks = noise
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule:
                velocity = self.policy(context, blocks, time.expand(count, -1)).float()
                blocks = blocks + delta[None, :, None] * velocity
        return blocks

    def _score(self, blocks, goal, history, past):
        count = len(blocks)
        # Score the same actuator-clipped controls that execution will receive.
        clipped = (blocks * self._action_std + self._action_mean).clamp(-1., 1.)
        blocks = (clipped - self._action_mean) / self._action_std
        actions = torch.cat((past[None].expand(count, -1, -1), blocks), dim=1) if past is not None else blocks
        with self._autocast():
            predicted = self.encoder.rollout(history[None].expand(count, -1, -1),
                                             self.encoder.action_encoder(actions), self.generate)
        return self._path_cost(predicted, goal)

    def _search(self, context, goal, history, past):
        noise = self._noise(self.initial_candidates)
        blocks = self._decode(noise, context)
        costs = self._score(blocks, goal, history, past)
        remaining = self.candidates - len(noise)
        if remaining:
            elites = costs.topk(self.elite_count, largest=False).indices
            parents = elites[torch.arange(remaining, device=self.device) % self.elite_count]
            refined_noise = self.anchor_weight * noise[parents] + self.refine_noise * self._noise(remaining)
            refined = self._decode(refined_noise, context)
            refined_costs = self._score(refined, goal, history, past)
            blocks = torch.cat((blocks, refined), dim=0)
            costs = torch.cat((costs, refined_costs), dim=0)
        return blocks, costs

    def _select_candidate(self, blocks, costs):
        if self.consensus_top == 1:
            return super()._select_candidate(blocks, costs)
        elites = costs.topk(self.consensus_top, largest=False).indices
        first = blocks[elites, 0]
        spread = (first - first.mean(dim=0)).square().sum(dim=-1)
        return int(elites[spread.argmin()])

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
            padding = [self.history[0]] * (self.policy.cfg.context - len(self.history))
            context = torch.stack(padding + self.history)
            history = torch.stack(self.frames)
            previous = self.executed[len(self.executed) - len(self.frames) + 1:]
            past = torch.stack(previous) if previous else None
            blocks, self.last_distance = self._search(context, goal, history, past)
            best = self._select_candidate(blocks, self.last_distance)
            raw = blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean
            self.queue = list(np.clip(raw, -1., 1.).reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        normalized_block = (block.reshape(-1) - self.a_mean) / self.a_std
        self.executed.append(torch.from_numpy(normalized_block).to(self.device))
        return block
