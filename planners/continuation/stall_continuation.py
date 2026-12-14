"""Refresh a winning warm plan after observed stalls."""

from collections import deque
from math import isfinite

from .continuation import ContinuationPlanningAgent


class StallContinuationPlanningAgent(ContinuationPlanningAgent):
    """Preserve long continuation unless active-goal progress has stalled.

    Over ``stall_window`` transitions, progress is the relative reduction from
    the oldest observed goal distance to the best subsequent observed distance.
    If this is below ``min_relative_progress``, select the best already sampled
    fresh proposal when the warm proposal would otherwise win. Then clear the
    distance window and allow ``cooldown_blocks`` replans without intervention.

    A naturally winning fresh proposal resolves a detected stall in the same
    way, without changing its selection. Goal changes and an already reached
    active reference clear the progress history. No subgoal is synthesized or
    skipped, and no policy sample or world-model rollout is added.
    """

    def __init__(self, policy_path, device='cuda', *, max_reuse=15,
                 stall_window=8, min_relative_progress=.05, cooldown_blocks=8,
                 **kwargs):
        if not isinstance(stall_window, int) or isinstance(stall_window, bool) or not 2 <= stall_window <= 64:
            raise ValueError('stall_window must be an integer between 2 and 64')
        if not isfinite(min_relative_progress) or not 0 < min_relative_progress < 1:
            raise ValueError('min_relative_progress must be finite and between zero and one')
        if not isinstance(cooldown_blocks, int) or isinstance(cooldown_blocks, bool) or not 1 <= cooldown_blocks <= 64:
            raise ValueError('cooldown_blocks must be an integer between 1 and 64')
        self.stall_window = stall_window
        self.min_relative_progress = min_relative_progress
        self.cooldown_blocks = cooldown_blocks
        super().__init__(policy_path, device, max_reuse=max_reuse, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._progress_distances = deque(maxlen=self.stall_window + 1)
        self._progress_goal_index = None
        self._plan_blocks = 0
        self._cooldown_until = 0
        self._stall_pending = False
        self.stall_events = 0
        self.stall_forced_refreshes = 0
        self.stall_natural_refreshes = 0

    def _observe_progress(self):
        self._plan_blocks += 1
        self._stall_pending = False
        if self.index != self._progress_goal_index:
            self._progress_distances.clear()
            self._progress_goal_index = self.index
            self._cooldown_until = 0

        distance = float((self.frames[-1] - self.goals[self.index]).square().sum())
        reached_radius = self.tau * float(self.gap[self.index])
        if distance <= reached_radius:
            # A terminal reference can remain active after it has been reached.
            self._progress_distances.clear()
            return
        self._progress_distances.append(distance)
        if len(self._progress_distances) < self.stall_window + 1 or self._plan_blocks < self._cooldown_until:
            return

        first, *following = self._progress_distances
        relative_progress = (first - min(following)) / max(first, 1e-8)
        self._stall_pending = relative_progress < self.min_relative_progress

    def _plan(self, policy_context):
        self._observe_progress()
        return super()._plan(policy_context)

    def _best_candidate(self, blocks):
        best = super()._best_candidate(blocks)
        if self._stall_pending:
            self.stall_events += 1
            if best == self.candidates:
                best = int(self.last_distance[:self.candidates].argmin())
                self.stall_forced_refreshes += 1
            else:
                self.stall_natural_refreshes += 1
            self._progress_distances.clear()
            self._cooldown_until = self._plan_blocks + self.cooldown_blocks + 1
            self._stall_pending = False
        return best

    def episode_diagnostics(self):
        return dict(super().episode_diagnostics(), stall_events=self.stall_events,
                    stall_forced_refreshes=self.stall_forced_refreshes,
                    stall_natural_refreshes=self.stall_natural_refreshes)
