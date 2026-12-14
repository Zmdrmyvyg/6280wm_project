"""Use the frozen encoder to emphasize colorful objects in goal scoring."""

import numpy as np
import torch

from planners.frozen.elite_noise_agent import EliteNoisePlanningAgent


class AppearanceCostPlanningAgent(EliteNoisePlanningAgent):
    """Weight latent errors using the encoder's response to goal desaturation.

    Visible boxes carry more chroma than the hand and table in the supplied
    reference images. Comparing the official encoding of a goal with the
    encoding after desaturation gives a per-goal weighting without estimating
    pixel positions, camera pose, or another model. Real live frames, policy
    outputs, and world-model rollouts use their ordinary input path.
    """

    def __init__(self, policy_path, device='cuda', appearance_weight=.60, **kwargs):
        if not 0 <= appearance_weight <= 1:
            raise ValueError('appearance_weight must be in [0, 1]')
        self.appearance_weight = appearance_weight
        super().__init__(policy_path, device, **kwargs)

    @staticmethod
    def _desaturate(frames):
        rgb = np.asarray(frames, dtype=np.float32)
        gray = rgb @ np.array([.299, .587, .114], dtype=np.float32)
        # Keep shading and luminance while reducing the color cue.
        return np.rint(.2 * rgb + .8 * gray[..., None]).clip(0, 255).astype(np.uint8)

    @torch.no_grad()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._appearance_weights = None
        if goal_frames is not None and self.appearance_weight:
            muted = self._encode(self._desaturate(goal_frames))
            contrast = (self.goals - muted).abs()
            scale = contrast.mean(dim=-1, keepdim=True)
            importance = (contrast / scale.clamp_min(1e-6)).clamp(max=4.)
            importance /= importance.mean(dim=-1, keepdim=True).clamp_min(1e-6)
            importance = torch.where(scale > 1e-6, importance, 1.)
            self._appearance_weights = torch.lerp(torch.ones_like(importance), importance, self.appearance_weight)

    def _path_cost(self, prediction, goal):
        if self._appearance_weights is None:
            return super()._path_cost(prediction, goal)
        distance = ((prediction.float() - goal).square() * self._appearance_weights[self.index]).sum(-1)
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        return torch.lerp(distance.amin(-1), terminal, self.terminal_weight)
