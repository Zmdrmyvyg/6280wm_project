"""Pair imagined suffix noise after a confirmed late reference arrival."""

from assignment.training.data.cache import STRIDE
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class LateSuffixMirroringPlanningAgent(TimedGoalPlanningAgent):
    """Keep fresh executable prefixes and pair only the unexecuted noise."""

    def __init__(self, policy_path, device='cuda', *, candidates=32, initial_candidates=None,
                 execute=2, log_switches=False, **kwargs):
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('suffix mirroring requires one proposal batch')
        if execute != 2:
            raise ValueError('suffix mirroring requires two executable blocks')
        self.log_switches = log_switches
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         execute=execute, **kwargs)
        if self.generate <= self.execute:
            raise ValueError('suffix mirroring requires an unexecuted suffix')

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._mirror_suffix = False
        self._episode_seed = seed
        periodic = len(self.goals) - 1 if self.goals is not None else 0
        # Match the staged planner's late gate and exclude the off-cadence final reference.
        self._late_switch_waypoint = 3 * periodic // 4 if periodic >= 4 else None

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        reached = current - 1
        if (not self._mirror_suffix and self._late_switch_waypoint is not None
                and current > previous and reached >= self._late_switch_waypoint):
            distance = (latent - self.goals[reached]).square().sum()
            self._mirror_suffix = bool(distance < self.tau * self.gap[reached])
            if self._mirror_suffix and self.log_switches:
                controls = STRIDE * len(self.executed)
                print(f'Late suffix switch seed={self._episode_seed} controls={controls} reference={reached}',
                      flush=True)
        return current

    def _noise(self, count):
        noise = super()._noise(count)
        if self._mirror_suffix:
            pairs = count // 2
            noise[pairs:2 * pairs, self.execute:] = -noise[:pairs, self.execute:]
        return noise
