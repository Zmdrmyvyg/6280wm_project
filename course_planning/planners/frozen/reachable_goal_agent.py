"""Temporarily steer stalled plans toward a reachable next reference."""

import torch

from planners.frozen.elite_noise_agent import EliteNoisePlanningAgent


class ReachableGoalPlanningAgent(EliteNoisePlanningAgent):
    """Use the same policy rollouts to test whether the next goal offers an exit.

    Normal tracking keeps the released relative-distance arrival rule. Once
    real progress stalls, a rollout must predict substantially more progress
    on the next goal to justify directing the policy toward it. Advancing the
    persistent goal still requires a real observed arrival.
    """

    def __init__(self, policy_path, device='cuda', stall_blocks=16, progress_fraction=.10,
                 minimum_forecast_gain=.15, initial_candidates=None, **kwargs):
        if stall_blocks < 1 or not 0 < progress_fraction < minimum_forecast_gain < 1:
            raise ValueError('invalid stall duration or progress thresholds')
        self.stall_blocks = stall_blocks
        self.progress_fraction = progress_fraction
        self.minimum_forecast_gain = minimum_forecast_gain
        if initial_candidates is None:
            initial_candidates = kwargs.get('candidates', 32)
        super().__init__(policy_path, device, initial_candidates=initial_candidates, **kwargs)
        if self.initial_candidates != self.candidates:
            raise ValueError('the reachable goals must be compared within one shared rollout batch')

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._observed = None
        self._best_observed = None
        self._still = 0
        self._use_next_goal = False

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        self._observed = latent
        if current != previous:
            self._best_observed = None
            self._still = 0
            self._use_next_goal = False
        if self._use_next_goal and current + 1 < len(self.goals):
            following = (latent - self.goals[current + 1]).square().sum()
            if following < self.tau * self.gap[current + 1]:
                self.index += 1
                self._best_observed = None
                self._still = 0
                self._use_next_goal = False
        anchor = float((latent - self.goals[self.index]).square().sum())
        magnitude = max(float(self.gap[self.index]), 1e-6)
        if self._best_observed is None or self._best_observed - anchor >= self.progress_fraction * magnitude:
            self._best_observed = anchor
            self._still = 0
        else:
            self._still += 1
        return self.index

    def _path_cost(self, prediction, goal):
        current = super()._path_cost(prediction, goal)
        if self._still < self.stall_blocks or self.index + 1 >= len(self.goals):
            self._use_next_goal = False
            return current
        next_goal = self.goals[self.index + 1]
        following = super()._path_cost(prediction, next_goal)
        origin = (self._observed - torch.stack((goal, next_goal))).square().sum(dim=-1)
        best = torch.stack((current.min(), following.min()))
        gain = (origin - best) / torch.maximum(origin, self.gap[self.index:self.index + 2]).clamp_min(1e-6)
        self._use_next_goal = bool(gain[1] >= torch.maximum(
            gain[0] + self.progress_fraction, gain.new_tensor(self.minimum_forecast_gain)))
        return following if self._use_next_goal else current
