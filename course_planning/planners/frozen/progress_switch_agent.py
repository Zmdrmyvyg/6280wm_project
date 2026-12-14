"""Switch frozen-policy samplers after confirmed reference progress."""

import torch

from planners.frozen.clean_prefix_agent import CleanPrefixPlanningAgent
from planners.frozen.midpoint_policy_agent import MidpointPolicyPlanningAgent


class ProgressSwitchPlanningAgent(CleanPrefixPlanningAgent):
    """Use conditional-prefix ranking until arrival in the later reference path.

    A real observation must satisfy the ordinary arrival test for a waypoint at
    or beyond the configured quarter of the periodic sequence. The default is
    the second quarter. Later decisions use independent midpoint proposals from
    the same frozen policy.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 n_steps=10, lag=0, temperature=.35, execute=2, policy_amp=True,
                 switch_quarter=2, **kwargs):
        if type(switch_quarter) is not int or switch_quarter not in (1, 2):
            raise ValueError('switch_quarter must be 1 or 2')
        if not isinstance(n_steps, int) or n_steps < 2 or n_steps % 2:
            raise ValueError('midpoint integration requires an even policy evaluation count')
        if lag != 0:
            raise ValueError('midpoint integration requires lag=0')
        self.switch_quarter = switch_quarter
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=initial_candidates,
                         n_steps=n_steps, lag=lag, temperature=temperature, execute=execute,
                         policy_amp=policy_amp, **kwargs)

        intervals = n_steps // 2
        self._midpoint_delta = -1. / intervals
        start = 1. - torch.arange(intervals, device=self.device, dtype=torch.float32) / intervals
        middle = start + .5 * self._midpoint_delta
        self._midpoint_schedule = tuple(zip(start.unbind(), middle.unbind()))

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._use_midpoint = False
        self._first_switch_waypoint = None
        if self.goals is not None:
            # The terminal frame can be off cadence. Require one periodic
            # reference per box before identifying the eligible waypoint.
            periodic = len(self.goals) - 1
            if periodic >= 4:
                self._first_switch_waypoint = periodic * self.switch_quarter // 4 - 1

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        reached = current - 1
        if (not self._use_midpoint and self._first_switch_waypoint is not None
                and current > previous and reached >= self._first_switch_waypoint):
            # A timeout also advances the index. Check the reached waypoint
            # using the same live-observation test as the ordinary planner.
            distance = (latent - self.goals[reached]).square().sum()
            if distance < self.tau * self.gap[reached]:
                self._use_midpoint = True
                self._parent_indices = None
                self._group_costs = None
        return current

    def _search(self, context, goal, history, past):
        if not self._use_midpoint:
            return super()._search(context, goal, history, past)
        blocks = MidpointPolicyPlanningAgent._decode(self, self._noise(self.candidates), context)
        self.last_candidate_evaluations = len(blocks)
        return blocks, self._score(blocks, goal, history, past)

    def _select_candidate(self, blocks, costs):
        if self._use_midpoint:
            return MidpointPolicyPlanningAgent._select_candidate(self, blocks, costs)
        return super()._select_candidate(blocks, costs)
