"""Score frozen-model rollouts using recent real prediction errors."""

from collections import deque

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ResidualFeedbackPlanningAgent(TimedGoalPlanningAgent):
    """Adjust the goal score from forecasts of actions that were actually executed.

    At the next observation, compare the frozen model's saved prefix forecast
    with the real encoding. Exponentially weighted residual moments can reduce
    the effect of unreliable latent dimensions and compensate for a repeated
    local bias in the score. The policy, rollout dynamics, and all action
    blocks use their original forward passes. The residual memory resets each
    episode and requires no fitted readout or additional candidate rollout.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, reliability=.65, bias_gain=.30,
                 residual_decay=.85, minimum_observations=4, initial_candidates=None, **kwargs):
        if not 0 <= reliability <= 1 or not 0 <= bias_gain <= 1 or not 0 <= residual_decay < 1:
            raise ValueError('invalid residual weights')
        if not isinstance(minimum_observations, int) or minimum_observations < 1:
            raise ValueError('minimum observations must be positive')
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('prediction feedback requires a single policy batch')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates, **kwargs)
        self.reliability = reliability
        self.bias_gain = bias_gain
        self.residual_decay = residual_decay
        self.minimum_observations = minimum_observations

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._prefix_forecasts = deque()
        self._prediction = None
        self._residual_mean = None
        self._residual_square = None
        self._observations = 0

    def goal_index(self, latent):
        if self._prefix_forecasts:
            residual = latent - self._prefix_forecasts.popleft()
            square = residual.square()
            if self._residual_mean is None:
                self._residual_mean = residual
                self._residual_square = square
            else:
                observed_fraction = 1 - self.residual_decay
                self._residual_mean = self._residual_mean.lerp(residual, observed_fraction)
                self._residual_square = self._residual_square.lerp(square, observed_fraction)
            self._observations += 1
        previous = self.index
        current = super().goal_index(latent)
        if current != previous:
            self._prefix_forecasts.clear()
        return current

    def _path_cost(self, prediction, goal):
        self._prediction = prediction
        if self._observations < self.minimum_observations or not (self.reliability or self.bias_gain):
            return super()._path_cost(prediction, goal)
        error = prediction.float() - goal
        if self.bias_gain:
            horizon = torch.arange(1, prediction.shape[1] + 1, device=self.device).sqrt().clamp_max(2.)
            bias = self.bias_gain * horizon[:, None] * self._residual_mean
            scale = self.gap[self.index].clamp_min(1e-6).sqrt()
            limit = (.30 * scale / bias.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.)
            error = error + bias * limit
        square = error.square()
        if self.reliability:
            typical = self._residual_square.mean().clamp_min(1e-6)
            precision = (1 + self._residual_square / typical).rsqrt()
            precision = precision / precision.mean()
            square = square * torch.lerp(torch.ones_like(precision), precision, self.reliability)
        distance = square.sum(-1)
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        return torch.lerp(distance.amin(-1), terminal, self.terminal_weight)

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        forecasts = self._prediction[best, :self.execute].float().clone()
        self._prefix_forecasts = deque(forecasts.unbind())
        self._prediction = None
        return best
