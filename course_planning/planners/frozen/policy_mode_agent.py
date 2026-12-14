"""Include proposals near the frozen policy's deterministic flow start."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class PolicyModePlanningAgent(TimedGoalPlanningAgent):
    """Spend a few proposal slots on central policy motions.

    Ordinary samples preserve coverage. A few proposals use lower initial
    noise, including one deterministic zero-noise sample. A small scoring
    preference for central starts applies when their frozen-model costs are
    close. The frozen policy generates every action from these inputs.
    """

    def __init__(self, policy_path, device='cuda', mode_candidates=4, prior_weight=.03,
                 initial_candidates=None, **kwargs):
        if initial_candidates is None:
            initial_candidates = kwargs.get('candidates', 32)
        super().__init__(policy_path, device, initial_candidates=initial_candidates, **kwargs)
        if self.initial_candidates != self.candidates or not 1 <= mode_candidates < self.candidates:
            raise ValueError('a single batch must include ordinary and mode proposals')
        if not 0 <= prior_weight <= 1 or self.temperature <= 0:
            raise ValueError('invalid central proposal prior or base temperature')
        self.mode_candidates = mode_candidates
        self.prior_weight = prior_weight
        self._scale = torch.linspace(0., .65, mode_candidates, device=self.device)[:, None, None]

    def _noise(self, count):
        noise = super()._noise(count)
        noise[-self.mode_candidates:] *= self._scale
        self._noise_strength = noise.square().mean(dim=(-1, -2)).sqrt() / self.temperature
        return noise

    def _search(self, context, goal, history, past):
        actions, costs = super()._search(context, goal, history, past)
        scale = (history[-1] - goal).square().sum()
        variance_preference = self._noise_strength.clamp(0., 1.)
        return actions, costs + self.prior_weight * scale * variance_preference
