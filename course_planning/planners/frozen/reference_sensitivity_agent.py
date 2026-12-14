"""Score predicted latents along frozen encoder directions sensitive to boxes."""

import numpy as np
import torch
from torch.nn import functional as F

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ReferenceSensitivityPlanningAgent(TimedGoalPlanningAgent):
    """Reweight the frozen-model goal score with per-reference feature contrasts.

    Apply color attenuation and local blur independently to each supplied goal
    image. Their finite differences in the frozen encoder describe sensitivity
    to visibly saturated content and its edges. Upweight prediction errors in
    that subspace. Observations and sampled policy actions use the usual path.
    The score uses no cross-frame pixel registration or camera geometry.
    """

    def __init__(self, policy_path, device='cuda', sensitivity_weight=.20, **kwargs):
        if not 0 <= sensitivity_weight <= 1:
            raise ValueError('sensitivity weight must lie in [0, 1]')
        self.sensitivity_weight = sensitivity_weight
        super().__init__(policy_path, device, **kwargs)

    @staticmethod
    def _reference_perturbations(frames):
        rgb = torch.from_numpy(np.ascontiguousarray(frames)).float()
        peak, floor = rgb.amax(dim=-1, keepdim=True), rgb.amin(dim=-1, keepdim=True)
        saturation = (peak - floor) / peak.clamp_min(1.)
        amount = ((saturation - .12) / .30).clamp(0., 1.)
        luminance = rgb @ torch.tensor([.299, .587, .114])
        color_muted = rgb.lerp(luminance[..., None], .8 * amount)
        count, height, width, _ = rgb.shape
        # The two inputs are tiled side by side. Blur them independently to
        # preserve the same valid image edges used by the frozen encoder.
        two_views = rgb.reshape(count, height, 2, width // 2, 3)
        two_views = two_views.permute(0, 2, 4, 1, 3).reshape(-1, 3, height, width // 2)
        blurred = F.avg_pool2d(F.pad(two_views, (4, 4, 4, 4), mode='replicate'), 9, stride=1)
        blurred = blurred.reshape(count, 2, 3, height, width // 2).permute(0, 3, 1, 4, 2).reshape_as(rgb)
        edge_muted = rgb.lerp(blurred, amount)
        return [x.round().clamp(0, 255).to(torch.uint8).numpy() for x in (color_muted, edge_muted)]

    @torch.no_grad()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._contrast_basis = None
        if goal_frames is None or not self.sensitivity_weight:
            return
        altered = self._reference_perturbations(goal_frames)
        contrast = torch.stack([self.goals - self._encode(images) for images in altered], dim=1)
        _, singular, basis = torch.linalg.svd(contrast, full_matrices=False)
        active = singular > torch.maximum(.05 * singular[:, :1], singular.new_tensor(1e-5))
        self._contrast_basis = (basis * active[..., None]).mT.contiguous()
        self._contrast_gain = self.sensitivity_weight * self.goals.shape[-1] / active.sum(-1).clamp_min(1)

    def _path_cost(self, prediction, goal):
        if self._contrast_basis is None:
            return super()._path_cost(prediction, goal)
        error = prediction.float() - goal
        residual = (error @ self._contrast_basis[self.index]).square().sum(-1)
        distance = error.square().sum(-1) + self._contrast_gain[self.index] * residual
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        return torch.lerp(distance.min(-1).values, terminal, self.terminal_weight)
