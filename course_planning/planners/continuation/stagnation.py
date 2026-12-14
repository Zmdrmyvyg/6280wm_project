"""Bounded subgoal threshold relaxation after observed progress stalls."""

from assignment.training.planning.agent import GoalPlanningAgent


class StagnationPlanningAgent(GoalPlanningAgent):
    """Advance at a wider radius after a plateau in the observed goal distance."""

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, *,
                 stall_blocks=24, stall_tau=.50, progress_fraction=.05, **kwargs):
        if not isinstance(stall_blocks, int) or stall_blocks < 1:
            raise ValueError('stall_blocks must be a positive integer')
        if not 0 <= tau < stall_tau <= 1:
            raise ValueError('need 0 <= tau < stall_tau <= 1')
        if not 0 < progress_fraction < 1:
            raise ValueError('progress_fraction must be between 0 and 1')
        super().__init__(policy_path, device, candidates, tau, **kwargs)
        self.stall_blocks = stall_blocks
        self.stall_tau = stall_tau
        self.progress_fraction = progress_fraction

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.relaxed_advances = 0
        self.longest_goal_dwell_blocks = 0
        self._reset_progress()

    def _reset_progress(self):
        self._progress_distance = float('inf')
        self._unimproved_blocks = 0
        self._goal_dwell_blocks = 0

    def goal_index(self, z):
        if self.index == len(self.goals) - 1:
            return self.index
        self._goal_dwell_blocks += 1
        self.longest_goal_dwell_blocks = max(self.longest_goal_dwell_blocks, self._goal_dwell_blocks)
        old_index = self.index
        super().goal_index(z)
        if self.index != old_index:
            self._reset_progress()
            return self.index

        distance = float((z - self.goals[self.index]).square().sum() / self.gap[self.index].clamp_min(1e-8))
        if distance + self.progress_fraction < self._progress_distance:
            self._progress_distance = distance
            self._unimproved_blocks = 0
        else:
            self._unimproved_blocks += 1
        if self._unimproved_blocks >= self.stall_blocks and distance < self.stall_tau:
            self.index += 1
            self.relaxed_advances += 1
            self._reset_progress()
        return self.index

    def episode_diagnostics(self):
        return {
            'relaxed_advances': self.relaxed_advances,
            'longest_goal_dwell_blocks': self.longest_goal_dwell_blocks,
        }
