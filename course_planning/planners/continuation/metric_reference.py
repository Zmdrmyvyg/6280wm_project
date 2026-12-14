"""Combine variance-weighted terminal ranking with relative goal advancement."""

from .metric import MetricPlanningAgent
from .reference import ReferencePlanningAgent


class MetricReferencePlanningAgent(MetricPlanningAgent):
    """Rank candidates with weighted latent errors and advance by visual proximity."""

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.typical_gap = None if self.gap is None else self.gap.median()

    def goal_index(self, z):
        return ReferencePlanningAgent.goal_index(self, z)
