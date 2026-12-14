"""Broaden a subset of policy proposals only when observed progress stalls."""

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class RecoveryNoisePlanningAgent(TimedGoalPlanningAgent):
    """Reserve a minority of the existing policy batch for recovery exploration.

    Most proposals keep the ordinary low temperature at every decision. After
    a plateau measured from real goal-embedding distances, a fixed minority
    starts from a broader noise distribution. No action is overwritten and
    the existing rollout budget, scoring, and timeout rule apply.
    """

    def __init__(self, policy_path, device='cuda', recovery_candidates=8, recovery_temperature=.70,
                 stall_blocks=10, progress_fraction=.08, initial_candidates=None, **kwargs):
        if stall_blocks < 1 or not 0 < progress_fraction < 1:
            raise ValueError('invalid real-observation plateau thresholds')
        if initial_candidates is None:
            initial_candidates = kwargs.get('candidates', 32)
        super().__init__(policy_path, device, initial_candidates=initial_candidates, **kwargs)
        if self.initial_candidates != self.candidates:
            raise ValueError('recovery proposals require a single policy batch')
        if not 1 <= recovery_candidates < self.candidates or not 0 < self.temperature < recovery_temperature <= 1:
            raise ValueError('invalid recovery proposal count or temperature')
        self.recovery_candidates = recovery_candidates
        self.recovery_temperature = recovery_temperature
        self.stall_blocks = stall_blocks
        self.progress_fraction = progress_fraction

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._observed_best = None
        self._flat_blocks = 0

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        distance = float((latent - self.goals[current]).square().sum())
        tolerance = self.progress_fraction * max(float(self.gap[current]), 1e-6)
        if current != previous or self._observed_best is None or self._observed_best - distance >= tolerance:
            self._observed_best = distance
            self._flat_blocks = 0
        else:
            self._flat_blocks += 1
        return current

    def _noise(self, count):
        noise = super()._noise(count)
        if self._flat_blocks >= self.stall_blocks:
            noise[-self.recovery_candidates:] *= self.recovery_temperature / self.temperature
        return noise
