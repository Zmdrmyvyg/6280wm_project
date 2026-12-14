"""Prefer plausible progress along the next local reference segment."""

from .trajectory import TrajectoryPlanningAgent


class PathScorePlanningAgent(TrajectoryPlanningAgent):
    """Rank rollout endpoints by active-goal distance and nearby forward progress."""

    def _score_predictions(self, predictions):
        offset = predictions[:, -1].float() - self.goals[self.index]
        terminal = offset.square().sum(-1)
        if self.index + 1 == len(self.goals):
            return terminal

        direction = self.goals[self.index + 1] - self.goals[self.index]
        length_sq = direction.square().sum().clamp_min(1e-8)
        fraction = ((offset * direction).sum(-1) / length_sq).clamp(0, 1)
        residual = (offset - fraction[:, None] * direction).square().sum(-1)
        # Blend back to terminal scoring when the endpoint strays from the path.
        near_path = (1 - residual / (0.5 * length_sq)).clamp(0, 1)
        return terminal - near_path * (terminal - residual + 0.15 * length_sq * fraction)
