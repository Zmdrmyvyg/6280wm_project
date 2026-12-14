"""Favor smooth transitions between already productive frozen-policy blocks."""

from collections import deque

import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ActionContinuityPlanningAgent(TimedGoalPlanningAgent):
    """Penalize exceptional changes at a replan while tracking the same reference.

    The penalty is relative to normal control variation within the adjacent
    blocks. It changes candidate ranking after two consecutive improvements in
    live latent distance. The policy draw, rollout, and selected controls stay
    on the ordinary timed planning path.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 continuity_weight=.15, progress_fraction=.05, temperature=.35,
                 execute=2, policy_amp=True, **kwargs):
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('action continuity requires one shared candidate batch')
        if not 0. <= continuity_weight <= .15 or not 0. < progress_fraction <= 1.:
            raise ValueError('invalid continuity weight or progress fraction')
        self.continuity_weight = continuity_weight
        self.progress_fraction = progress_fraction
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         temperature=temperature, execute=execute, policy_amp=policy_amp, **kwargs)
        self._control_scale = self._action_std.reshape(STRIDE, RAW_ACTION_DIM).square().mean(0)
        self._control_scale = self._control_scale.sqrt().clamp_min(1e-6)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._live_distances = deque(maxlen=3)

    def goal_index(self, latent):
        previous = self.index
        active = super().goal_index(latent)
        if self.continuity_weight:
            if active != previous:
                self._live_distances.clear()
            self._live_distances.append((latent - self.goals[active]).square().sum())
        return active

    def _rank_continuity(self, blocks, costs):
        normalized = torch.cat((self.executed[-1][None], blocks[:, 0]), dim=0)
        controls = (normalized * self._action_std + self._action_mean).clamp(-1., 1.)
        controls = controls.reshape(-1, STRIDE, RAW_ACTION_DIM)
        changes = controls.diff(dim=1) / self._control_scale
        typical = changes.square().mean(dim=-1).sqrt().median(dim=-1).values
        typical = torch.maximum(typical[0], typical[1:]).clamp_min(.05)
        joins = (controls[1:, 0] - controls[0, -1]) / self._control_scale
        join_size = joins.square().mean(dim=-1).sqrt()
        severity = (join_size / typical - 1.5).clamp(0., 1.)
        quartiles = torch.quantile(costs, costs.new_tensor((.25, .75)))
        penalized = costs + self.continuity_weight * (quartiles[1] - quartiles[0]) * severity
        return torch.where(costs.isfinite().all() & severity.isfinite().all(), penalized, costs)

    def _search(self, context, goal, history, past):
        blocks, costs = super()._search(context, goal, history, past)
        if not self.continuity_weight or not self.executed or len(self._live_distances) < 3:
            return blocks, costs
        older, middle, latest = self._live_distances
        scale = torch.maximum(older, self.gap[self.index]).clamp_min(1e-6)
        if bool((older > middle) & (middle > latest)
                & (older - latest >= self.progress_fraction * scale)):
            costs = self._rank_continuity(blocks, costs)
        return blocks, costs
