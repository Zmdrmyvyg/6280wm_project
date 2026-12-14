"""Check waypoint arrival using comparison of ordinary RGB component areas."""

import numpy as np
from scipy import ndimage

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class AppearanceConnectivityPlanningAgent(TimedGoalPlanningAgent):
    """Confirm reference changes in the connected appearance of colorful content.

    The observation cue uses size fractions of saturated connected components.
    It takes the closest reference view for each live view and vetoes an early
    waypoint advance only if both agree. Component coordinates, camera geometry, and
    additional learned parameters play no role. The policy and rollout search
    still generate and select every executable action.
    """

    _neighbors = np.ones((3, 3), dtype=bool)

    def __init__(self, policy_path, device='cuda', appearance_margin=.20, minimum_change=.10,
                 extra_blocks=8, **kwargs):
        if appearance_margin < 0 or minimum_change < 0 or not isinstance(extra_blocks, int) or extra_blocks < 0:
            raise ValueError('invalid appearance gate settings')
        self.appearance_margin = appearance_margin
        self.minimum_change = minimum_change
        self.extra_blocks = extra_blocks
        super().__init__(policy_path, device, **kwargs)

    @classmethod
    def _describe(cls, frame):
        descriptors = []
        for view in np.split(frame, 2, axis=1):
            peak = view.max(axis=-1).astype(np.float32)
            color = peak - view.min(axis=-1)
            saturated = (color >= 28) & (color >= .26 * peak)
            connected = ndimage.binary_closing(saturated, structure=cls._neighbors)
            labels, count = ndimage.label(connected, structure=cls._neighbors)
            sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
            sizes = sizes[sizes >= 8]
            ordered = np.sort(sizes)[-4:][::-1]
            features = np.zeros(4, np.float32)
            if ordered.size:
                features[:ordered.size] = ordered / sizes.sum()
            descriptors.append(features)
        return np.stack(descriptors)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._appearance = None
        if goal_frames is not None:
            self._appearance = np.stack([self._describe(frame) for frame in (init_frame, *goal_frames)])

    def step(self, frame):
        self._last_rgb = frame
        return super().step(frame)

    def _before_waypoint(self, descriptor, index):
        previous, target = self._appearance[index:index + 2]
        reference = np.abs(previous[:, None] - target).sum(axis=-1)
        gap = .5 * (reference.min(axis=0).mean() + reference.min(axis=1).mean())
        preceding = np.abs(descriptor[:, None] - previous).sum(axis=-1).min(axis=1)
        current = np.abs(descriptor[:, None] - target).sum(axis=-1).min(axis=1)
        return bool(gap >= self.minimum_change and np.all(current > preceding + self.appearance_margin * gap))

    def goal_index(self, latent):
        previous = self.index
        descriptor = None
        while self.index + 1 < len(self.goals):
            if (latent - self.goals[self.index]).square().sum() >= self.tau * self.gap[self.index]:
                break
            if descriptor is None:
                descriptor = self._describe(self._last_rgb)
            if self._before_waypoint(descriptor, self.index):
                break
            self.index += 1
        if self.index != previous:
            self._goal_age = 0
        self._goal_age += 1
        if self.goal_timeout and self._goal_age > self.goal_timeout and self.index + 1 < len(self.goals):
            needs_time = False
            if self._goal_age <= self.goal_timeout + self.extra_blocks:
                if descriptor is None:
                    descriptor = self._describe(self._last_rgb)
                needs_time = self._before_waypoint(descriptor, self.index)
            if not needs_time:
                self.index += 1
                self._goal_age = 1
        if self.index != previous:
            self.queue.clear()
        return self.index
