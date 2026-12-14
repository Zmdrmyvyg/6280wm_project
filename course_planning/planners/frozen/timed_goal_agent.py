"""Keep frozen-policy planning moving through an ordered sequence of goals."""

from planners.frozen.elite_noise_agent import EliteNoisePlanningAgent


class TimedGoalPlanningAgent(EliteNoisePlanningAgent):
    """Give each reference waypoint a bounded number of observation blocks.

    A verified arrival still uses the released latent-distance rule. The clock
    counts incoming frames, so changing the number of queued action blocks
    leaves the timeout duration unchanged. This follows the timeout ablation
    in the December 1 Team 17 slides.
    """

    def __init__(self, policy_path, device='cuda', goal_timeout=24, **kwargs):
        if not isinstance(goal_timeout, int) or goal_timeout < 0:
            raise ValueError('goal_timeout must be a nonnegative number of observation blocks')
        self.goal_timeout = goal_timeout
        super().__init__(policy_path, device, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._goal_age = 0

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        if current != previous:
            self._goal_age = 0
        self._goal_age += 1
        if self.goal_timeout and self._goal_age > self.goal_timeout and current < len(self.goals) - 1:
            self.index += 1
            self._goal_age = 1
        if self.index != previous:
            self.queue.clear()
        return self.index
