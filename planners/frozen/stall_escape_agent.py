"""Rank policy proposals for escape from an observed latent plateau."""

from collections import deque

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class StallEscapePlanningAgent(TimedGoalPlanningAgent):
    """Favor brief movement away from recently visited states during a stall.

    The normal score ranks the frozen policy's proposals by closest approach to
    the active waypoint. When an actual observation has failed to progress,
    add a bounded bonus for predicted short-term latents that leave a small
    history of real observations. This can break a recurring motion without
    generating scripted recovery actions or increasing the candidate budget.
    """

    def __init__(self, policy_path, device='cuda', escape_after=10, escape_weight=.5,
                 progress_fraction=.08, novelty_radius=.18, **kwargs):
        if not isinstance(escape_after, int) or escape_after < 1 or not 0 <= escape_weight <= 1:
            raise ValueError('invalid stall duration or escape weight')
        if not 0 < progress_fraction < 1 or not 0 < novelty_radius <= 1:
            raise ValueError('invalid latent progress or novelty scale')
        super().__init__(policy_path, device, **kwargs)
        self.escape_after = escape_after
        self.escape_weight = escape_weight
        self.progress_fraction = progress_fraction
        self.novelty_radius = novelty_radius

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._recent = deque(maxlen=16)
        self._best_observed = None
        self._flat_blocks = 0

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        self._recent.append(latent)
        distance = float((latent - self.goals[current]).square().sum())
        threshold = self.progress_fraction * max(float(self.gap[current]), 1e-6)
        if previous != current or self._best_observed is None or self._best_observed - distance >= threshold:
            self._best_observed = distance
            self._flat_blocks = 0
        else:
            self._flat_blocks += 1
        return current

    def _path_cost(self, prediction, goal):
        normal = super()._path_cost(prediction, goal)
        if not self.escape_weight or self._flat_blocks < self.escape_after:
            return normal
        recent = torch.stack(list(self._recent)[::2])
        distance = (prediction[:, :4, None].float() - recent).square().sum(-1).amin(-1)
        gap = self.gap[self.index].clamp_min(1e-6)
        novelty = (distance / (self.novelty_radius * gap)).clamp(0., 1.).mean(-1)
        current = (self._recent[-1] - goal).square().sum()
        scale = torch.maximum(.25 * current, .5 * gap)
        return normal - self.escape_weight * scale * novelty
