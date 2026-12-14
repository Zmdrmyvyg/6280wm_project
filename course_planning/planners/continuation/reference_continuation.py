"""Combine relative subgoal advancement with warm action proposals."""

from .continuation import ContinuationPlanningAgent
from .reference import ReferencePlanningAgent


class ReferenceContinuationPlanningAgent(ContinuationPlanningAgent):
    """Rescore the shifted plan against the current visual reference."""

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.typical_gap = None if self.gap is None else self.gap.median()

    def goal_index(self, z):
        return ReferencePlanningAgent.goal_index(self, z)
