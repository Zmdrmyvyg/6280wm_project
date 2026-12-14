"""Calibrate late forecast scores using fully executed policy prefixes."""

import torch

from planners.frozen.antithetic_policy_agent import AntitheticPolicyPlanningAgent


class OptimismFeedbackPlanningAgent(AntitheticPolicyPlanningAgent):
    """Penalize late predicted improvements after repeated realized shortfalls.

    Compare the goal error at the last executed block of each chosen prefix
    with its saved frozen-model forecast. A signed moving average of that
    discrepancy affects ranking only on a measured same-waypoint plateau.
    All candidates use the original mirrored policy batch and model rollout.
    """

    def __init__(self, policy_path, device='cuda', minimum_prefixes=4, stall_blocks=8,
                 progress_fraction=.08, decay=.70, deadband=.04, penalty_cap=.22,
                 terminal_only=False, temperature=.35, execute=2, policy_amp=True, **kwargs):
        if not isinstance(minimum_prefixes, int) or minimum_prefixes < 4:
            raise ValueError('minimum_prefixes must be at least four')
        if not isinstance(stall_blocks, int) or stall_blocks < 1:
            raise ValueError('stall_blocks must be a positive integer')
        if not 0. < progress_fraction <= 1. or not 0. <= decay < 1.:
            raise ValueError('invalid progress threshold or moving average decay')
        if not 0. <= deadband < 1. or not 0. <= penalty_cap <= .5:
            raise ValueError('invalid optimism deadband or penalty cap')
        self.minimum_prefixes = minimum_prefixes
        self.stall_blocks = stall_blocks
        self.progress_fraction = progress_fraction
        self.decay = decay
        self.deadband = deadband
        self.penalty_cap = penalty_cap
        self.terminal_only = terminal_only
        super().__init__(policy_path, device, temperature=temperature, execute=execute,
                         policy_amp=policy_amp, **kwargs)
        steps = torch.arange(1, self.generate + 1, device=self.device, dtype=torch.float32)
        self._late_weight = ((steps - self.execute).clamp_min(0.) / max(1, self.generate - self.execute)).square()

    def _reset_waypoint_evidence(self):
        self._best_error = None
        self._optimism = None
        self._matched_prefixes = 0
        self._prefix_end = None
        self._prefix_forecast = None
        self._scoring_prediction = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._reset_waypoint_evidence()
        self._goal_scale = None
        if self.gap is not None:
            typical = self.gap.median().clamp_min(1e-6)
            self._goal_scale = self.gap.clamp_min(.25 * typical)

    def goal_index(self, latent):
        previous = self.index
        active = super().goal_index(latent)
        if active != previous:
            self._reset_waypoint_evidence()
        if not self.penalty_cap or (self.terminal_only and active + 1 < len(self.goals)):
            return active

        error = (latent - self.goals[active]).square().sum()
        scale = self._goal_scale[active]
        if self._best_error is None:
            self._best_error = error
            self._flat_blocks = torch.zeros((), dtype=torch.long, device=self.device)
        else:
            improved = self._best_error - error >= self.progress_fraction * scale
            self._best_error = torch.where(improved, error, self._best_error)
            self._flat_blocks = torch.where(improved, 0, self._flat_blocks + 1)

        # The parent appends each emitted block to executed. Matching its end
        # count excludes unexecuted queued actions when the waypoint changes.
        if self._prefix_end is not None and len(self.executed) >= self._prefix_end:
            if len(self.executed) == self._prefix_end:
                residual = ((error - self._prefix_forecast) / scale).clamp(-1., 1.)
                self._optimism = residual if self._optimism is None else self._optimism.lerp(
                    residual, 1. - self.decay)
                self._matched_prefixes += 1
            self._prefix_end = None
            self._prefix_forecast = None
        return active

    def _path_cost(self, prediction, goal):
        normal = super()._path_cost(prediction, goal)
        if not self.penalty_cap or (self.terminal_only and self.index + 1 < len(self.goals)):
            return normal
        self._scoring_prediction = prediction
        if self._matched_prefixes < self.minimum_prefixes or prediction.shape[1] <= self.execute:
            return normal

        weight = (self._optimism - self.deadband).clamp(0., self.penalty_cap)
        late_cost = self._goal_scale[self.index] * weight * self._late_weight[:prediction.shape[1]]
        distance = (prediction.float() - goal).square().sum(dim=-1) + late_cost
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        corrected = torch.lerp(distance.amin(dim=-1), terminal, self.terminal_weight)
        gate = (self._flat_blocks >= self.stall_blocks) & (weight > 0.)
        return torch.where(gate, corrected, normal)

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        if self._scoring_prediction is not None:
            predicted = self._scoring_prediction[best, self.execute - 1].float()
            self._prefix_forecast = (predicted - self.goals[self.index]).square().sum()
            self._prefix_end = len(self.executed) + self.execute
            self._scoring_prediction = None
        return best
