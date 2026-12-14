"""Sample frozen-policy plans with matched-compute midpoint integration."""

from contextlib import nullcontext

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class MidpointPolicyPlanningAgent(TimedGoalPlanningAgent):
    """Integrate the frozen velocity field using two evaluations per step.

    With the standard ten policy evaluations, five explicit midpoint steps
    replace ten Euler steps. Candidate noise, world-model scoring, subgoal
    timing, and the selected action queue follow the timed planner.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 n_steps=10, lag=0, temperature=.35, execute=2, policy_amp=True, **kwargs):
        if not isinstance(n_steps, int) or n_steps < 2 or n_steps % 2:
            raise ValueError('midpoint integration requires an even policy evaluation count')
        if lag != 0:
            raise ValueError('midpoint integration requires lag=0')
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('midpoint integration uses one batch of independent proposals')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         n_steps=n_steps, lag=lag, temperature=temperature, execute=execute,
                         policy_amp=policy_amp, **kwargs)

        intervals = n_steps // 2
        self._midpoint_delta = -1. / intervals
        start = 1. - torch.arange(intervals, device=self.device, dtype=torch.float32) / intervals
        middle = start + .5 * self._midpoint_delta
        self._midpoint_schedule = tuple(zip(start.unbind(), middle.unbind()))

    def _decode(self, noise, context):
        batch_size = len(noise)
        context = context[None].expand(batch_size, -1, -1)
        actions = noise
        delta = self._midpoint_delta
        with self._autocast() if self.policy_amp else nullcontext():
            for start, middle in self._midpoint_schedule:
                slope = self.policy(context, actions, start.expand(batch_size, self.generate)).float()
                midpoint = actions + .5 * delta * slope
                slope = self.policy(context, midpoint, middle.expand(batch_size, self.generate)).float()
                actions = actions + delta * slope
        return actions
