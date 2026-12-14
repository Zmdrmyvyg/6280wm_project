"""Carry promising policy noise across replans while observing the live state."""

import math

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class TemporalNoisePlanningAgent(TimedGoalPlanningAgent):
    """Give part of the next policy batch continuity with recent trajectories.

    Shift selected initial noises by the number of executed blocks. Append
    fresh noise at the tail and decode the entire sequence again with the
    frozen policy conditioned on the actual observation. The world model
    scores one batch of fresh and correlated proposals from that same state.
    Clear the noise bank when the waypoint changes or progress stays flat.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, memory_candidates=12,
                 memory_elites=4, retention=.75, stall_blocks=8, progress_fraction=.05,
                 shift=True, **kwargs):
        if not isinstance(memory_candidates, int) or not 0 <= memory_candidates < candidates:
            raise ValueError('memory candidates must leave room for fresh samples')
        if not isinstance(memory_elites, int) or not 1 <= memory_elites <= candidates:
            raise ValueError('memory elites must fit the proposal batch')
        if not 0 <= retention <= 1 or not 0 < progress_fraction < 1 or stall_blocks < 1:
            raise ValueError('invalid retention or observation progress thresholds')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates, **kwargs)
        self.memory_candidates = memory_candidates
        self.memory_elites = memory_elites
        self.retention = retention
        self.fresh_weight = math.sqrt(1 - retention ** 2)
        self.stall_blocks = stall_blocks
        self.progress_fraction = progress_fraction
        self.shift = shift

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._noise_bank = None
        self._observed_best = None
        self._flat_blocks = 0

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        if current != previous:
            self._noise_bank = None
            self._observed_best = None
        distance = float((latent - self.goals[current]).square().sum())
        threshold = self.progress_fraction * max(float(self.gap[current]), 1e-6)
        if self._observed_best is None or self._observed_best - distance >= threshold:
            self._observed_best = distance
            self._flat_blocks = 0
        else:
            self._flat_blocks += 1
        if self._flat_blocks >= self.stall_blocks:
            self._noise_bank = None
        return current

    def _search(self, context, goal, history, past):
        initial = self._noise(self.candidates)
        if self.memory_candidates and self._noise_bank is not None:
            inherited = initial[-self.memory_candidates:]
            indices = torch.arange(len(inherited), device=self.device) % len(self._noise_bank)
            parents = self._noise_bank[indices]
            if self.shift:
                overlap = self.generate - self.execute
                inherited[:, :overlap] = (self.retention * parents[:, self.execute:] +
                                           self.fresh_weight * inherited[:, :overlap])
            else:
                inherited.copy_(self.retention * parents + self.fresh_weight * inherited)
        blocks = self._decode(initial, context)
        costs = self._score(blocks, goal, history, past)
        if self.memory_candidates and self._flat_blocks < self.stall_blocks:
            indices = costs.topk(self.memory_elites, largest=False).indices
            self._noise_bank = initial[indices].clone()
        return blocks, costs
