"""Recover a stalled goal index using nearby reference images."""

from assignment.training.planning.agent import GoalPlanningAgent


class RecoveryPlanningAgent(GoalPlanningAgent):
    """Retarget to a confirmed closer reference after observed progress stalls."""

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, *,
                 stall_blocks=24, closer_ratio=.70, confirmation_blocks=3,
                 lookback=4, lookahead=2, cooldown_blocks=48, progress_fraction=.05,
                 **kwargs):
        if any(not isinstance(value, int) or value < 1 for value in (stall_blocks, confirmation_blocks)):
            raise ValueError('stall_blocks and confirmation_blocks must be positive integers')
        if any(not isinstance(value, int) or value < 0 for value in (lookback, lookahead, cooldown_blocks)):
            raise ValueError('lookback, lookahead, and cooldown_blocks must be nonnegative integers')
        if lookback + lookahead == 0:
            raise ValueError('recovery requires at least one neighboring reference')
        if not (0 < closer_ratio < 1 and 0 < progress_fraction < 1):
            raise ValueError('closer_ratio and progress_fraction must be between 0 and 1')
        super().__init__(policy_path, device, candidates, tau, **kwargs)
        self.stall_blocks = stall_blocks
        self.closer_ratio = closer_ratio
        self.confirmation_blocks = confirmation_blocks
        self.lookback, self.lookahead = lookback, lookahead
        self.cooldown_blocks = cooldown_blocks
        self.progress_fraction = progress_fraction

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._blocks = 0
        self._next_recovery_block = 0
        self.rewinds = 0
        self.forward_recoveries = 0
        self.max_goal_index = 0
        self._reset_progress()

    def _clear_confirmation(self):
        self._candidate = None
        self._candidate_hits = 0

    def _reset_progress(self):
        self._best_distance = float('inf')
        self._unimproved_blocks = 0
        self._clear_confirmation()

    def _nearby_reference(self, z, active_distance):
        start = max(0, self.index - self.lookback)
        stop = min(len(self.goals), self.index + self.lookahead + 1)
        scores = (self.goals[start:stop] - z).square().sum(-1)
        # A neighbor must beat this tightened active-goal distance to win.
        scores[self.index - start] = self.closer_ratio * active_distance
        return start + int(scores.argmin())

    def goal_index(self, z):
        self._blocks += 1
        old_index = self.index
        super().goal_index(z)
        if self.index != old_index:
            self.max_goal_index = max(self.max_goal_index, self.index)
            self._reset_progress()
            return self.index

        active_distance = (z - self.goals[self.index]).square().sum()
        distance = float(active_distance / self.gap[self.index].clamp_min(1e-8))
        if distance <= self.tau:
            # The terminal goal stays active while it still matches the observation.
            self._reset_progress()
            return self.index
        if distance + self.progress_fraction < self._best_distance:
            self._best_distance = distance
            self._unimproved_blocks = 0
            self._clear_confirmation()
            return self.index
        self._unimproved_blocks += 1
        if self._unimproved_blocks < self.stall_blocks or self._blocks < self._next_recovery_block:
            return self.index

        target = self._nearby_reference(z, active_distance)
        if target == self.index:
            self._clear_confirmation()
            return self.index
        if target != self._candidate:
            self._candidate, self._candidate_hits = target, 0
        self._candidate_hits += 1
        if self._candidate_hits == self.confirmation_blocks:
            if target < self.index:
                self.rewinds += 1
            else:
                self.forward_recoveries += 1
            self.index = target
            self.max_goal_index = max(self.max_goal_index, self.index)
            self.queue.clear()
            self._next_recovery_block = self._blocks + self.cooldown_blocks
            self._reset_progress()
        return self.index

    def episode_diagnostics(self):
        return {
            'rewinds': self.rewinds,
            'forward_recoveries': self.forward_recoveries,
            'max_goal_index': self.max_goal_index,
        }
