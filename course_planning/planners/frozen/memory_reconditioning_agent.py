"""Adapt a previously useful policy plan through the frozen flow sampler."""

from contextlib import nullcontext

import torch

from planners.frozen.path_cost_agent import PathCostPlanningAgent
from planners.frozen.subgoal_replay_agent import SubgoalReplayPlanningAgent


class MemoryReconditioningPlanningAgent(SubgoalReplayPlanningAgent):
    """Use successful episode-local actions to initialize a few fresh proposals.

    Retrieval uses observed progress and nearby historical contexts. The frozen
    policy denoises a partially noised copy from the current observation rather
    than directly replaying the old trajectory. The frozen world model scores
    these and ordinary policy samples from the real observation history.
    """

    def __init__(self, policy_path, device='cuda', warm_noise=.35, warm_steps=4,
                 policy_amp=True, **kwargs):
        if not 0 < warm_noise <= 1 or not isinstance(warm_steps, int) or warm_steps < 1:
            raise ValueError('need a positive warm start noise level and number of denoising steps')
        super().__init__(policy_path, device, **kwargs)
        self.warm_noise = warm_noise
        self.policy_amp = policy_amp
        schedule = torch.linspace(warm_noise, 0., warm_steps + 1, device=self.device)
        self._warm_schedule = tuple(zip(schedule[:-1].unbind(), schedule.diff().unbind()))

    def _propose(self, context):
        self._proposal_context = context[0]
        self._retrieved = self._nearby_memory()
        self._replayed = []
        self._sampled_count = len(context)
        fresh_contexts = context
        if self._retrieved:
            self.recovery_decisions += 1
            fresh_contexts = context[:-self.recovery_candidates]
        self._fresh_count = len(fresh_contexts)
        precision = self._autocast() if self.policy_amp else nullcontext()
        with precision:
            fresh = PathCostPlanningAgent._propose(self, fresh_contexts)
            if not self._retrieved:
                return fresh
            count = self.recovery_candidates
            saved = torch.stack([self._retrieved[i % len(self._retrieved)].plan for i in range(count)])
            noise = torch.randn(saved.shape, device=self.device, generator=self.generator)
            warm = torch.lerp(saved, noise, self.warm_noise)
            current = context[:count]
            for time, delta in self._warm_schedule:
                velocity = self.policy(current, warm, time.expand(count, self.generate)).float()
                warm = warm + delta * velocity
        return torch.cat((fresh, warm))
