"""Rank plans by the continuation quality supported by their executed prefix."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class PrefixSupportPlanningAgent(TimedGoalPlanningAgent):
    """Cross-check a candidate's favorable future against similar prefixes.

    Only the first few blocks of the selected trajectory will be executed.
    Plans with similar predicted observations during those blocks provide
    alternative continuations of the same immediate motion. A soft average
    over those continuation costs reduces the effect of a lucky long suffix.
    An isolated plan keeps its own score when its nearest neighbors are far.
    """

    def __init__(self, policy_path, device='cuda', support_neighbors=4,
                 support_weight=.65, initial_candidates=None, **kwargs):
        if not isinstance(support_neighbors, int) or support_neighbors < 1:
            raise ValueError('support_neighbors must be a positive integer')
        if not 0. <= support_weight <= 1.:
            raise ValueError('support_weight must be between zero and one')
        candidates = kwargs.get('candidates', 32)
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('prefix support compares every candidate in one shared batch')
        self.support_neighbors = support_neighbors
        self.support_weight = support_weight
        super().__init__(policy_path, device, initial_candidates=candidates, **kwargs)

    def _path_cost(self, prediction, goal):
        costs = super()._path_cost(prediction, goal)
        if self.support_weight == 0. or len(costs) < 2:
            return costs

        prefix = prediction[:, :self.execute].float().flatten(1)
        distances = torch.cdist(prefix, prefix, compute_mode='donot_use_mm_for_euclid_dist').square()
        distances.fill_diagonal_(torch.inf)
        count = min(self.support_neighbors, len(costs) - 1)
        nearby, neighbors = distances.topk(count, largest=False)
        bandwidth = nearby[:, -1].median().clamp_min(1e-6)
        weights = (-nearby / bandwidth).exp()
        supported = (costs + (weights * costs[neighbors]).sum(-1)) / (1. + weights.sum(-1))
        return torch.lerp(costs, supported, self.support_weight)
