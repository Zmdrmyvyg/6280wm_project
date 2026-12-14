"""Temporarily rank policy paths toward a recently confirmed reference's successor."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ConfirmedAnchorPlanningAgent(TimedGoalPlanningAgent):
    """Use a short, observed detour when the ordinary near-term forecast stalls.

    The detour only changes ranking. An earlier anchor needs two recent live
    matches, and the same forecast batch must predict progress toward its
    supplied successor. The reference clock and the policy sampler are shared
    with the timed planner.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 stall_blocks=8, attempt_blocks=8, cooldown_blocks=8, lookback=6,
                 progress_fraction=.08, temperature=.35, execute=2, policy_amp=True,
                 consensus_top=1, **kwargs):
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('confirmed anchors require one shared candidate batch')
        if consensus_top != 1:
            raise ValueError('confirmed anchors require consensus_top=1')
        if not all(isinstance(length, int) and length >= 2
                   for length in (stall_blocks, attempt_blocks, cooldown_blocks, lookback)):
            raise ValueError('stall, attempt, cooldown, and lookback must be at least two blocks')
        if not 0. < progress_fraction < 1.:
            raise ValueError('progress_fraction must be between zero and one')
        self.stall_blocks = stall_blocks
        self.attempt_blocks = attempt_blocks
        self.cooldown_blocks = cooldown_blocks
        self.lookback = lookback
        self.progress_fraction = progress_fraction
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         temperature=temperature, execute=execute, policy_amp=policy_amp,
                         consensus_top=consensus_top, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._gap_floor = None if self.gap is None else (.25 * self.gap.median()).clamp_min(1e-6)
        self._observations = 0
        self._best_active_error = None
        self._stalled = 0
        self._detour = None
        self._retry_after = 0

    def _finish_detour(self):
        self._detour = None
        self._retry_after = self._observations + self.cooldown_blocks
        self._stalled = 0
        self.queue.clear()

    def goal_index(self, latent):
        previous = self.index
        active = super().goal_index(latent)
        self._observations += 1
        error = (latent - self.goals[active]).square().sum()
        threshold = self.progress_fraction * self.gap[active].maximum(self._gap_floor)
        if (active != previous or self._best_active_error is None
                or bool(self._best_active_error - error >= threshold)):
            self._best_active_error = error
            self._stalled = 0
        else:
            self._stalled += 1

        if self._detour is not None:
            target = self._detour
            target_error = (latent - self.goals[target]).square().sum()
            target_threshold = self.progress_fraction * self.gap[target].maximum(self._gap_floor)
            if bool(self._best_detour_error - target_error >= target_threshold):
                self._best_detour_error = target_error
                self._detour_progress_at = self._observations
            if (active != previous or self._observations >= self._detour_until
                    or self._observations - self._detour_progress_at >= max(2, self.execute)
                    or bool(target_error < self.tau * self.gap[target])):
                self._finish_detour()
        return active

    def _confirmed_successor(self):
        if len(self.frames) < 2:
            return None
        live = torch.stack(self.frames[-2:])
        distances = (live[:, None, :] - self.goals).square().sum(dim=-1)
        nearest = distances.argmin(dim=-1)
        anchor = int(nearest[-1])
        if not max(0, self.index - self.lookback) <= anchor <= self.index - 2:
            return None
        tolerance = self.tau * self.gap[anchor]
        current = distances[:, anchor]
        adjacent = distances[:, anchor + 1]
        if anchor > 0:
            adjacent = torch.minimum(adjacent, distances[:, anchor - 1])
        supported = (nearest == anchor) & (current < tolerance) & (current + .10 * tolerance < adjacent)
        if not bool(supported.all()) or bool(self.gap[anchor + 1] < .08 * self._gap_floor):
            return None
        return anchor + 1

    @staticmethod
    def _short_cost(prediction, target):
        # Both predicted observations must support a choice across the short prefix.
        return (prediction[:, :2].float() - target).square().sum(dim=-1).amax(dim=-1)

    def _path_cost(self, prediction, goal):
        active = self.index
        if self._detour is not None:
            return self._short_cost(prediction, self.goals[self._detour])
        if (active < len(self.goals) // 2 or self._stalled < self.stall_blocks
                or self._observations < self._retry_after or prediction.shape[1] < 2):
            return super()._path_cost(prediction, goal)
        target = self._confirmed_successor()
        if target is None:
            return super()._path_cost(prediction, goal)

        live = self.frames[-1]
        direct_start = (live - goal).square().sum()
        direct_gain = direct_start - self._short_cost(prediction, goal).min()
        direct_scale = direct_start.maximum(self.gap[active]).maximum(self._gap_floor)
        if bool(direct_gain >= self.progress_fraction * direct_scale):
            return super()._path_cost(prediction, goal)

        successor = self.goals[target]
        alternative = self._short_cost(prediction, successor)
        start = (live - successor).square().sum()
        scale = start.maximum(self.gap[target]).maximum(self._gap_floor)
        if bool((start >= self.tau * self.gap[target])
                & (start - alternative.min() >= self.progress_fraction * scale)):
            self._detour = target
            self._detour_until = self._observations + self.attempt_blocks
            self._detour_progress_at = self._observations
            self._best_detour_error = start
            return alternative
        return super()._path_cost(prediction, goal)
