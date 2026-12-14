"""Spend more of the fixed candidate budget on fresh prefixes while opening."""

import torch

from planners.frozen.clean_prefix_agent import CleanPrefixPlanningAgent
from planners.frozen.midpoint_then_clean_prefix_agent import MidpointThenCleanPrefixPlanningAgent


class WideOpeningCleanPrefixPlanningAgent(MidpointThenCleanPrefixPlanningAgent):
    """Use 24 fresh proposals early and the original CleanPrefix search later.

    The opening gives each of four candidate prefixes two conditional suffixes.
    All groups include their original proposal when averaging predicted costs.
    The same observed reference arrival as the midpoint hybrid restores the
    16 fresh proposals and 16 completions of the original late search.
    """

    def __init__(self, policy_path, device='cuda', **kwargs):
        super().__init__(policy_path, device, **kwargs)
        if (self.candidates, self.initial_candidates, self.prefix_parents, self.prefix_blocks, self.execute) != (
                32, 16, 4, 2, 2):
            raise ValueError('wide opening requires 32 slots, four two-block parents and native late allocation')

    def _search(self, context, goal, history, past):
        if self._confirmed_switch:
            return super()._search(context, goal, history, past)

        ordinary = self._decode(self._noise(24), context)
        costs = self._score(ordinary, goal, history, past)
        self._parent_indices = costs.topk(self.prefix_parents, largest=False).indices
        prefixes = ordinary[self._parent_indices, :self.prefix_blocks].repeat_interleave(2, dim=0)
        completed = self._complete(prefixes, context)
        completion_costs = self._score(completed, goal, history, past)
        groups = torch.cat((costs[self._parent_indices, None], completion_costs.reshape(self.prefix_parents, 2)), dim=1)
        self._group_costs = groups.mean(dim=1)
        self.last_candidate_evaluations = len(ordinary) + len(completed)
        return torch.cat((ordinary, completed)), torch.cat((costs, completion_costs))

    def _select_candidate(self, blocks, costs):
        return CleanPrefixPlanningAgent._select_candidate(self, blocks, costs)
