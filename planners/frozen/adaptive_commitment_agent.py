"""Follow a frozen-policy plan while its forecast agrees with observations."""

import torch

from planners.frozen.residual_feedback_agent import ResidualFeedbackPlanningAgent


class AdaptiveCommitmentPlanningAgent(ResidualFeedbackPlanningAgent):
    """Permit a longer grasp or carry prefix while checking it every block.

    The planner keeps the usual candidate score by default. It checks the
    selected plan against the released encoder's next observation and clears
    queued blocks when the world-model prediction becomes unreliable. Past
    the ordinary commitment length, remaining blocks also need to predict
    progress toward the active goal. Continuing a prefix needs no rollout.
    """

    def __init__(self, policy_path, device='cuda', execute=4, minimum_commitment=2,
                 error_floor=.12, error_multiplier=4., progress_fraction=.02,
                 reliability=0., bias_gain=0., **kwargs):
        if not isinstance(minimum_commitment, int) or not 1 <= minimum_commitment <= execute:
            raise ValueError('minimum commitment must be between one block and execute')
        if error_floor <= 0 or error_multiplier < 1 or not 0 <= progress_fraction < 1:
            raise ValueError('invalid forecast or progress threshold')
        super().__init__(policy_path, device, execute=execute, reliability=reliability,
                         bias_gain=bias_gain, **kwargs)
        self.minimum_commitment = minimum_commitment
        self.error_floor = error_floor
        self.error_multiplier = error_multiplier
        self.progress_fraction = progress_fraction

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._typical_gap = self.gap.median().clamp_min(1e-6) if self.gap is not None else None
        self._first_block_error = None
        self._decision_distance = None

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        self._decision_distance = (self.frames[-1] - self.goals[self.index]).square().sum()
        return best

    def goal_index(self, latent):
        previous = self.index
        forecast = self._prefix_forecasts[0] if self._prefix_forecasts else None
        age = self.execute - len(self._prefix_forecasts) + 1
        current = super().goal_index(latent)
        if forecast is None:
            return current

        error_per_block = (latent - forecast).square().sum() / age
        typical_error = self._first_block_error
        if age == 1:
            self._first_block_error = error_per_block if typical_error is None else typical_error.lerp(
                error_per_block, 1 - self.residual_decay)
        if current != previous or not self.queue:
            return current

        scale = self.gap[current].clamp_min(.25 * self._typical_gap)
        allowed_error = self.error_floor * scale
        if typical_error is not None:
            allowed_error = torch.maximum(allowed_error, self.error_multiplier * typical_error)
        distance = (latent - self.goals[current]).square().sum()
        reject = (error_per_block > allowed_error) | (distance > self._decision_distance + allowed_error)
        if age >= self.minimum_commitment:
            predicted_remaining = (torch.stack(tuple(self._prefix_forecasts)) - self.goals[current]).square().sum(-1)
            projected_gain = distance - predicted_remaining.min()
            reject = reject | (projected_gain < self.progress_fraction * scale)
        if bool(reject):
            self.queue.clear()
            self._prefix_forecasts.clear()
        return current
