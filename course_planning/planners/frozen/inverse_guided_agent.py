"""Seed some frozen-policy proposals with the released JEPA inverse head."""

from contextlib import nullcontext

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class InverseGuidedPlanningAgent(TimedGoalPlanningAgent):
    """Use frozen inverse dynamics to initialize the first action token.

    The inverse head is part of the released SMWM checkpoint and expects two
    nearby latent observations. For a fraction of the proposals, provide the
    current latent and a short step toward the active goal. Noise and denoise
    the estimated action with the frozen policy. The predicted inverse action
    is an input to the flow sampler. The ordinary sampled proposals remain in
    the same fixed-size batch, and all final trajectories are ranked normally.
    """

    def __init__(self, policy_path, device='cuda', guided_candidates=8, guide_noise=.45,
                 guide_fraction=.24, guide_after=0, initial_candidates=None, **kwargs):
        if initial_candidates is None:
            initial_candidates = kwargs.get('candidates', 32)
        super().__init__(policy_path, device, initial_candidates=initial_candidates, **kwargs)
        if self.initial_candidates != self.candidates or not 0 <= guided_candidates < self.candidates:
            raise ValueError('use a single batch with at least one ordinary proposal')
        if not 0 < guide_noise <= 1 or not 0 < guide_fraction <= .5 or guide_after < 0:
            raise ValueError('invalid inverse guidance strength or activation time')
        if not hasattr(self.encoder, 'inverse'):
            raise ValueError('inverse guidance requires the released SMWM architecture')
        self.guided_candidates = guided_candidates
        self.guide_noise = guide_noise
        self.guide_after = guide_after
        self._fractions = torch.linspace(.5 * guide_fraction, 1.5 * guide_fraction,
                                         guided_candidates, device=self.device)[:, None]
        self._noise_time = torch.ones(self.candidates, self.generate, device=self.device)
        if guided_candidates:
            self._noise_time[-guided_candidates:, 0] = guide_noise

    def _search(self, context, goal, history, past):
        if not self.guided_candidates or self._goal_age <= self.guide_after:
            return super()._search(context, goal, history, past)

        start = history[-1]
        near_goal = start + self._fractions * (goal - start)
        pairs = torch.cat((start[None].expand_as(near_goal), near_goal), dim=-1)
        anchor = self.encoder.inverse(pairs).float()
        proposals = self._noise(self.candidates)
        first = proposals[-self.guided_candidates:, 0]
        proposals[-self.guided_candidates:, 0] = torch.lerp(anchor, first, self.guide_noise)
        context = context[None].expand(self.candidates, -1, -1)
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule:
                velocity = self.policy(context, proposals, time * self._noise_time).float()
                proposals = proposals + (delta * self._noise_time)[..., None] * velocity
        return proposals, self._score(proposals, goal, history, past)
