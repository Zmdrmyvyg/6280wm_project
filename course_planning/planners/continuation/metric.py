"""Terminal scoring with partially variance-normalized latent distances."""

from math import isfinite

from .trajectory import TrajectoryPlanningAgent


class MetricPlanningAgent(TrajectoryPlanningAgent):
    """Reweight latent errors during ranking and use raw distances for advancement."""

    def __init__(self, policy_path, device='cuda', *, weight_power=1., **kwargs):
        if not isfinite(weight_power) or weight_power < 0:
            raise ValueError('weight_power must be finite and nonnegative')
        super().__init__(policy_path, device, **kwargs)
        self._weights = (self.z_std.median() / self.z_std).pow(weight_power).clamp(.5, 2.)

    def _score_predictions(self, predictions):
        residual = predictions[:, -1].float() - self.goals[self.index]
        return (residual.square() * self._weights).sum(-1)
