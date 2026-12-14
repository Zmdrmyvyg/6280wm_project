"""Cover opposite initial noise directions within one frozen policy batch."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class AntitheticPolicyPlanningAgent(TimedGoalPlanningAgent):
    """Sample mirrored initial noises while retaining the frozen action generator.

    A Gaussian noise and its negation have the same marginal distribution.
    Pairing them covers both sides of a local variation before the policy's
    nonlinear denoising steps. Every trajectory goes through one unchanged
    policy decode and one world-model evaluation, within the same total cap.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, paired_fraction=1.,
                 initial_candidates=None, **kwargs):
        if not 0 <= paired_fraction <= 1:
            raise ValueError('paired fraction must be in [0, 1]')
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('antithetic noise requires one proposal batch')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates, **kwargs)
        self.paired_fraction = paired_fraction

    def _noise(self, count):
        pairs = int(count * self.paired_fraction // 2)
        independent = super()._noise(count - pairs)
        return torch.cat((independent, -independent[:pairs])) if pairs else independent
