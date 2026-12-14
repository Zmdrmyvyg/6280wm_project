"""Rank frozen-policy proposals with the released latent scales."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class CheckpointMetricTimedPlanningAgent(TimedGoalPlanningAgent):
    """Apply bounded inverse-scale weights during ranking only."""

    def __init__(self, policy_path, device='cuda', *, strength=1., **kwargs):
        if not 0. <= strength <= 1.:
            raise ValueError('strength must be between zero and one')
        super().__init__(policy_path, device, **kwargs)
        self._metric_weights = None
        if strength:
            self._metric_weights = (self.z_std.median() / self.z_std).clamp(.5, 2.)
            if strength != 1.:
                self._metric_weights = 1. + strength * (self._metric_weights - 1.)

    def _path_cost(self, prediction, goal):
        if self._metric_weights is None:
            return super()._path_cost(prediction, goal)
        distance = ((prediction.float() - goal).square() * self._metric_weights).sum(-1)
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        closest = distance.amin(-1)
        return torch.lerp(closest, terminal, self.terminal_weight)
