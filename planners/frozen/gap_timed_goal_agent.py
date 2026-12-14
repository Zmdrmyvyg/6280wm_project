"""Allocate reference-waypoint time using frozen latent displacement."""

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class GapTimedGoalPlanningAgent(TimedGoalPlanningAgent):
    """Give small reference transitions less time and larger transitions more.

    Timeouts depend only on distances between released goal embeddings. Real
    arrivals still use the released latent-distance rule. The planner leaves
    action generation and scoring to the frozen models.
    """

    def __init__(self, policy_path, device='cuda', goal_timeout=22, minimum_timeout=12,
                 maximum_timeout=34, **kwargs):
        if not 1 <= minimum_timeout <= goal_timeout <= maximum_timeout:
            raise ValueError('timeouts must be ordered and positive')
        self.base_timeout = goal_timeout
        self.minimum_timeout = minimum_timeout
        self.maximum_timeout = maximum_timeout
        super().__init__(policy_path, device, goal_timeout=goal_timeout, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._deadlines = None
        if self.gap is not None:
            regular = self.gap.median().clamp_min(1e-6)
            scaled = self.base_timeout * (self.gap / regular).sqrt()
            self._deadlines = scaled.round().clamp(self.minimum_timeout, self.maximum_timeout).int().tolist()

    def goal_index(self, latent):
        self.goal_timeout = self._deadlines[self.index]
        return super().goal_index(latent)
