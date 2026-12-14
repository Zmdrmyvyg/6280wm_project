"""Switch from midpoint to Euler after confirmed visual reference progress."""

from planners.frozen.midpoint_policy_agent import MidpointPolicyPlanningAgent
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class MidpointToTimedPlanningAgent(MidpointPolicyPlanningAgent):
    """Keep midpoint sampling until a live arrival in the later reference path."""

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._use_timed = False
        # The terminal frame can be off cadence. Use the second quarter of the
        # remaining ordered references only when there is one for each box.
        periodic = len(self.goals) - 1 if self.goals is not None else 0
        self._first_switch_waypoint = periodic // 2 - 1 if periodic >= 4 else None

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        reached = current - 1
        if (not self._use_timed and self._first_switch_waypoint is not None
                and current > previous and reached >= self._first_switch_waypoint):
            # The ordinary clock can advance without arrival. Require the
            # released latent-distance test on the same live observation.
            distance = (latent - self.goals[reached]).square().sum()
            if distance < self.tau * self.gap[reached]:
                self._use_timed = True
        return current

    def _decode(self, noise, context):
        if self._use_timed:
            return TimedGoalPlanningAgent._decode(self, noise, context)
        return super()._decode(noise, context)
