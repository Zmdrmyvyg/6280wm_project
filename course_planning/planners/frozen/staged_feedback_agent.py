"""Use mirrored sampling and forecast feedback after a late reference arrival."""

from assignment.training.data.cache import STRIDE
from planners.frozen.antithetic_feedback_agent import AntitheticFeedbackPlanningAgent
from planners.frozen.midpoint_to_timed_agent import MidpointToTimedPlanningAgent
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class StagedFeedbackPlanningAgent(MidpointToTimedPlanningAgent, AntitheticFeedbackPlanningAgent):
    """Add the combined planner's ranking and sampling late in the reference path.

    Before the late visual arrival, candidate generation and scoring follow
    midpoint-to-Euler. Forecast errors accumulate from the executed prefix in
    all phases so the feedback score has observations when activated.
    """

    def __init__(self, policy_path, device='cuda', log_switches=False, **kwargs):
        self.log_switches = log_switches
        super().__init__(policy_path, device, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._use_late_feedback = False
        self._episode_seed = seed
        periodic = len(self.goals) - 1 if self.goals is not None else 0
        self._late_switch_waypoint = 3 * periodic // 4 if periodic >= 4 else None

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        reached = current - 1
        if (not self._use_late_feedback and self._late_switch_waypoint is not None
                and current > previous and reached >= self._late_switch_waypoint):
            distance = (latent - self.goals[reached]).square().sum()
            if distance < self.tau * self.gap[reached]:
                self._use_late_feedback = True
                if self.log_switches:
                    controls = STRIDE * len(self.executed)
                    print(f'Late feedback switch seed={self._episode_seed} controls={controls} reference={reached}',
                          flush=True)
        return current

    def _noise(self, count):
        if self._use_late_feedback:
            return super()._noise(count)
        return TimedGoalPlanningAgent._noise(self, count)

    def _path_cost(self, prediction, goal):
        if self._use_late_feedback:
            return super()._path_cost(prediction, goal)
        self._prediction = prediction
        return TimedGoalPlanningAgent._path_cost(self, prediction, goal)
