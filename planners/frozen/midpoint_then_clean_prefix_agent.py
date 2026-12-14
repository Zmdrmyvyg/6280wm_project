"""Use midpoint proposals until the supplied reference path is halfway confirmed."""

from assignment.training.data.cache import STRIDE
from planners.frozen.clean_prefix_agent import CleanPrefixPlanningAgent
from planners.frozen.midpoint_policy_agent import MidpointPolicyPlanningAgent
from planners.frozen.progress_switch_agent import ProgressSwitchPlanningAgent


class MidpointThenCleanPrefixPlanningAgent(ProgressSwitchPlanningAgent):
    """Allocate continuations only after an observed arrival on the later path.

    Early searches use the native independent midpoint batch and closest-path
    score. Once the inherited arrival test confirms a later reference, use
    the native clean-prefix groups and execute the selected original parent.
    """

    def __init__(self, policy_path, device='cuda', *, log_switches=False, **kwargs):
        self.log_switches = log_switches
        super().__init__(policy_path, device, **kwargs)

    @property
    def _confirmed_switch(self):
        # The original switch names its observed-arrival latch for its late solver.
        return self._use_midpoint

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._episode_seed = seed

    def goal_index(self, latent):
        was_confirmed = self._confirmed_switch
        active = super().goal_index(latent)
        if self.log_switches and self._confirmed_switch and not was_confirmed:
            controls = STRIDE * len(self.executed)
            print(f'Clean prefix switch seed={self._episode_seed} controls={controls} reference={active - 1}',
                  flush=True)
        return active

    def _search(self, context, goal, history, past):
        if self._confirmed_switch:
            return CleanPrefixPlanningAgent._search(self, context, goal, history, past)
        proposals = MidpointPolicyPlanningAgent._decode(self, self._noise(self.candidates), context)
        self.last_candidate_evaluations = len(proposals)
        return proposals, self._score(proposals, goal, history, past)

    def _select_candidate(self, blocks, costs):
        if self._confirmed_switch:
            return CleanPrefixPlanningAgent._select_candidate(self, blocks, costs)
        return MidpointPolicyPlanningAgent._select_candidate(self, blocks, costs)
