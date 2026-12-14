"""Gate continuation plans after unusually large one-step prediction errors."""

from math import isfinite
from statistics import mean, median

import torch

from .continuation import ContinuationPlanningAgent


class ResidualContinuationPlanningAgent(ContinuationPlanningAgent):
    """Use the previous executed transition to decide when to trust a warm plan."""

    def __init__(self, policy_path, device='cuda', *, residual_window=16, residual_multiplier=3., **kwargs):
        if not isinstance(residual_window, int) or residual_window < 1:
            raise ValueError('residual_window must be a positive integer')
        if not isfinite(residual_multiplier) or residual_multiplier <= 0:
            raise ValueError('residual_multiplier must be finite and positive')
        self.residual_window = residual_window
        self.residual_multiplier = residual_multiplier
        super().__init__(policy_path, device, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._predicted_next = None
        self._residuals = []
        self._gate_warm = False
        self.residual_flags = 0
        self.residual_warm_to_fresh = 0

    def _plan(self, policy_context):
        self._gate_warm = False
        if self._predicted_next is not None:
            residual = float((self._predicted_next - self.frames[-1]).square().mean())
            if len(self._residuals) >= self.residual_window:
                reference = median(self._residuals[-self.residual_window:])
                threshold = self.residual_multiplier * max(reference, torch.finfo(torch.float32).eps)
                self._gate_warm = residual > threshold
                self.residual_flags += self._gate_warm
            self._residuals.append(residual)
        return super()._plan(policy_context)

    def _best_candidate(self, blocks):
        best = super()._best_candidate(blocks)
        if self._gate_warm and best == self.candidates:
            self.residual_warm_to_fresh += 1
            return int(self.last_distance[:self.candidates].argmin())
        return best

    @torch.no_grad()
    def step(self, frame):
        block = super().step(frame)
        context = torch.stack(self.frames)[None]
        # There is now one executed action for each observed frame in this window.
        actions = torch.stack(self.executed[-len(self.frames):])[None]
        with self._autocast():
            self._predicted_next = self.encoder.rollout(context, self.encoder.action_encoder(actions), 1)[0, 0].float()
        return block

    def episode_diagnostics(self):
        count = len(self._residuals)
        return dict(
            super().episode_diagnostics(),
            residual_count=count,
            residual_flags=self.residual_flags,
            residual_warm_to_fresh=self.residual_warm_to_fresh,
            residual_mean=mean(self._residuals) if count else None,
            residual_median=median(self._residuals) if count else None,
            residual_max=max(self._residuals, default=None),
        )
