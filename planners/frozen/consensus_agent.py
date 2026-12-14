"""Choose an original action proposal by agreement among high-ranking plans.

The selector follows CIS 6280 Team 32's December 1 presentation, slides 5–6.
It uses the frozen world model to rank proposals and the normalized first
block alone to measure agreement. By default it uses the official terminal
distance and proposal temperature, with trajectory scoring also available.
"""

import torch

from planners.frozen.path_cost_agent import PathCostPlanningAgent


class ConsensusPlanningAgent(PathCostPlanningAgent):
    """Pick the top-ranked proposal closest to the elite mean first block."""

    def __init__(self, policy_path, device='cuda', candidates=16, consensus_top=4,
                 temperature=1., terminal_weight=1., **kwargs):
        if not isinstance(consensus_top, int) or not 1 <= consensus_top <= candidates:
            raise ValueError('consensus_top must be an integer from 1 to candidates')
        self.consensus_top = consensus_top
        super().__init__(policy_path, device, candidates=candidates, temperature=temperature,
                         terminal_weight=terminal_weight, **kwargs)

    def _select_candidate(self, blocks, costs):
        eligible = torch.argsort(costs, stable=True)[:self.consensus_top]
        first = blocks[eligible, 0].float()
        discrepancy = (first - first.mean(dim=0)).square().sum(dim=-1)
        return int(eligible[discrepancy.argmin()])
