"""Discount correlated prediction errors seen in recent real observations."""

from collections import deque

import torch

from planners.frozen.residual_feedback_agent import ResidualFeedbackPlanningAgent


class DirectionalFeedbackPlanningAgent(ResidualFeedbackPlanningAgent):
    """Use an episode-local residual subspace in the goal score.

    The released latent coordinates can have correlated forecast errors. A
    small orthogonal basis from the last few measured errors reduces reliance
    on the strongest shared directions. The policy and world model run exactly
    the original computations, and the correction applies to scoring alone.
    """

    def __init__(self, policy_path, device='cuda', direction_weight=.35, direction_rank=2,
                 history_size=8, **kwargs):
        if not 0 <= direction_weight <= 1 or not 1 <= direction_rank <= history_size:
            raise ValueError('invalid residual basis settings')
        self.direction_weight = direction_weight
        self.direction_rank = direction_rank
        self.history_size = history_size
        super().__init__(policy_path, device, reliability=0., **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._recent_residuals = deque(maxlen=self.history_size)

    def goal_index(self, latent):
        if self._prefix_forecasts:
            self._recent_residuals.append(latent - self._prefix_forecasts[0])
        return super().goal_index(latent)

    def _path_cost(self, prediction, goal):
        if not self.direction_weight or len(self._recent_residuals) < self.minimum_observations:
            return super()._path_cost(prediction, goal)
        self._prediction = prediction
        residuals = torch.stack(tuple(self._recent_residuals))
        _, strengths, vectors = torch.linalg.svd(residuals, full_matrices=False)
        rank = min(self.direction_rank, len(strengths))
        valid = strengths[:rank] >= torch.maximum(.15 * strengths[0], strengths.new_tensor(1e-5))
        basis = vectors[:rank].mT * valid
        error = prediction.float() - goal
        if self.bias_gain:
            horizon = torch.arange(1, prediction.shape[1] + 1, device=self.device).sqrt().clamp_max(2.)
            bias = self.bias_gain * horizon[:, None] * self._residual_mean
            gap = self.gap[self.index].clamp_min(1e-6).sqrt()
            limit = (.30 * gap / bias.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.)
            error = error + bias * limit
        direction = (error @ basis).square().sum(-1)
        distance = (error.square().sum(-1) - self.direction_weight * direction).clamp_min(0.)
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        return torch.lerp(distance.amin(-1), terminal, self.terminal_weight)
