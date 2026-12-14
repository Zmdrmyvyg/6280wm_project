"""RGB-only arrival guard for frozen continuation planning.

The last observed RGB frames are retained as fixed color-layout features. A
latent-triggered advancement is vetoed only if the same color contradicts the
active reference in both views on every confirmation frame. Insufficient image
evidence abstains. No simulator state, learned feature model, or new goal is used.
"""

from collections import deque
from math import isfinite

import numpy as np
from scipy.ndimage import label

from .continuation import ContinuationPlanningAgent


COLORS = {'blue': (195., 240.), 'orange': (15., 55.), 'purple': (270., 315.)}


class RGBGuardContinuationPlanningAgent(ContinuationPlanningAgent):
    def __init__(self, policy_path, device='cuda', *, max_reuse=15,
                 rgb_confirmation_frames=2, rgb_layout_distance=.12,
                 rgb_min_pixels=20, rgb_min_area_ratio=.65,
                 rgb_max_occlusion=.35, rgb_min_component_pixels=4, **kwargs):
        if (not isinstance(rgb_confirmation_frames, int) or isinstance(rgb_confirmation_frames, bool)
                or not 2 <= rgb_confirmation_frames <= 4):
            raise ValueError('rgb_confirmation_frames must be an integer between 2 and 4')
        if not isfinite(rgb_layout_distance) or not 0 < rgb_layout_distance < 1:
            raise ValueError('rgb_layout_distance must be finite and between zero and one')
        for name, value in [('rgb_min_area_ratio', rgb_min_area_ratio), ('rgb_max_occlusion', rgb_max_occlusion)]:
            if not isfinite(value) or not 0 < value < 1:
                raise ValueError(f'{name} must be finite and between zero and one')
        for name, value in [('rgb_min_pixels', rgb_min_pixels), ('rgb_min_component_pixels', rgb_min_component_pixels)]:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if kwargs.get('goal_confirmation', 1) != 1:
            raise ValueError('Use rgb_confirmation_frames to preserve baseline latent arrival')
        self.rgb_confirmation_frames = rgb_confirmation_frames
        self.rgb_layout_distance = rgb_layout_distance
        self.rgb_min_pixels = rgb_min_pixels
        self.rgb_min_area_ratio = rgb_min_area_ratio
        self.rgb_max_occlusion = rgb_max_occlusion
        self.rgb_min_component_pixels = rgb_min_component_pixels
        # Set configuration before parent initialization calls the overridden reset.
        super().__init__(policy_path, device, max_reuse=max_reuse, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._rgb_goals = None if goal_frames is None else [self._rgb_features(frame) for frame in goal_frames]
        self._rgb_history = deque(maxlen=self.rgb_confirmation_frames)
        self.rgb_observed_frames = 0
        self.rgb_proposed_advances = 0
        self.rgb_vetoed_advances = 0
        self.rgb_abstained_advances = 0
        self.rgb_allowed_advances = 0
        self.rgb_last_verdict = None

    def _rgb_features(self, frame):
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[1] != 2 * frame.shape[0]:
            raise ValueError('RGB guard expects two square RGB views tiled horizontally')
        if frame.dtype != np.uint8:
            raise ValueError('RGB guard expects uint8 observations')
        views = []
        size = frame.shape[0]
        for start in (0, size):
            rgb = frame[:, start:start + size].astype(np.float32) / 255.
            red, green, blue = np.moveaxis(rgb, -1, 0)
            maximum, minimum = rgb.max(axis=-1), rgb.min(axis=-1)
            delta = maximum - minimum
            hue = np.zeros_like(maximum)
            valid = delta > 0
            for channel, formula, offset in ((red, green - blue, 0.), (green, blue - red, 120.),
                                             (blue, red - green, 240.)):
                mask = valid & (maximum == channel)
                hue[mask] = offset + 60. * formula[mask] / delta[mask]
            hue %= 360.
            saturation = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 0)
            white = (maximum >= .55) & (saturation <= .20)
            colors = {}
            for name, (low, high) in COLORS.items():
                mask = (hue >= low) & (hue <= high) & (saturation >= .45) & (maximum >= .25)
                components, _ = label(mask)
                counts = np.bincount(components.ravel())
                keep = counts >= self.rgb_min_component_pixels
                keep[0] = False
                mask = keep[components]
                ys, xs = np.nonzero(mask)
                colors[name] = {
                    'area': int(len(xs)), 'mask': mask,
                    # Image-width units retain a simple camera-resolution scaling.
                    'centroid': None if not len(xs) else np.array([xs.mean(), ys.mean()]) / size,
                }
            views.append({'size': size, 'colors': colors, 'white': white})
        return views

    def _rgb_pair_evidence(self, current, reference, color):
        live, goal = current['colors'][color], reference['colors'][color]
        evidence = {'live_pixels': live['area'], 'goal_pixels': goal['area']}
        if current['size'] != reference['size']:
            return dict(evidence, status='uncertain', reason='different_image_sizes')
        if min(live['area'], goal['area']) < self.rgb_min_pixels:
            return dict(evidence, status='uncertain', reason='insufficient_visible_area')
        area_ratio = min(live['area'], goal['area']) / max(live['area'], goal['area'])
        evidence['area_ratio'] = area_ratio
        if area_ratio < self.rgb_min_area_ratio:
            return dict(evidence, status='uncertain', reason='area_or_occlusion_change')
        # A white hand over where a colored surface should be is ambiguous.
        occlusion = max(float((current['white'] & goal['mask']).sum()) / goal['area'],
                        float((reference['white'] & live['mask']).sum()) / live['area'])
        evidence['white_occlusion_fraction'] = occlusion
        if occlusion > self.rgb_max_occlusion:
            return dict(evidence, status='uncertain', reason='white_hand_occlusion')
        distance = float(np.linalg.norm(live['centroid'] - goal['centroid']))
        return dict(evidence, centroid_distance=distance,
                    status='contradiction' if distance > self.rgb_layout_distance else 'agreement')

    def rgb_goal_evidence(self, index):
        """Serializable diagnostics for a goal, without changing any planner state."""
        if self._rgb_goals is None or len(self._rgb_history) < self.rgb_confirmation_frames:
            return {'verdict': 'abstain', 'reason': 'insufficient_observed_history', 'colors': {}}
        goal = self._rgb_goals[index]
        colors = {
            color: [[self._rgb_pair_evidence(frame[view], goal[view], color) for view in (0, 1)]
                    for frame in self._rgb_history]
            for color in COLORS
        }
        # Compare every cached frame with this goal. This also checks subsequent
        # latent-close goals reached inside a single baseline while-loop call.
        for color, frames in colors.items():
            if all(view['status'] == 'contradiction' for frame in frames for view in frame):
                return {'verdict': 'veto', 'reason': f'confirmed_{color}_layout_contradiction', 'colors': colors}
        if any(view['status'] == 'contradiction' for frames in colors.values() for frame in frames for view in frame):
            return {'verdict': 'abstain', 'reason': 'unconfirmed_layout_contradiction', 'colors': colors}
        if any(all(view['status'] == 'agreement' for frame in frames for view in frame) for frames in colors.values()):
            return {'verdict': 'allow', 'reason': 'visible_layout_agrees', 'colors': colors}
        return {'verdict': 'abstain', 'reason': 'insufficient_visibility', 'colors': colors}

    def _observe_rgb(self, frame):
        self._rgb_history.append(self._rgb_features(frame))
        self.rgb_observed_frames += 1

    def step(self, frame):
        # Observe on every frame, before latent arrival is tested.
        self._observe_rgb(frame)
        return super().step(frame)

    def goal_index(self, z):
        while self.index < len(self.goals) - 1 and (
            (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]
        ):
            self.rgb_proposed_advances += 1
            evidence = self.rgb_goal_evidence(self.index)
            self.rgb_last_verdict = evidence['reason']
            if evidence['verdict'] == 'veto':
                self.rgb_vetoed_advances += 1
                break
            if evidence['verdict'] == 'abstain':
                self.rgb_abstained_advances += 1
            else:
                self.rgb_allowed_advances += 1
            self.index += 1
        return self.index

    def episode_diagnostics(self):
        return dict(super().episode_diagnostics(), rgb_observed_frames=self.rgb_observed_frames,
                    rgb_proposed_advances=self.rgb_proposed_advances,
                    rgb_vetoed_advances=self.rgb_vetoed_advances,
                    rgb_abstained_advances=self.rgb_abstained_advances,
                    rgb_allowed_advances=self.rgb_allowed_advances,
                    rgb_last_verdict=self.rgb_last_verdict)
