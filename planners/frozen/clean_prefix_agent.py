"""Rank frozen-policy prefixes by the quality of conditional continuations."""

from contextlib import nullcontext

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class CleanPrefixPlanningAgent(TimedGoalPlanningAgent):
    """Use half the rollout budget to test promising policy action prefixes.

    The released flow policy accepts a separate noise time for each action
    block. During completion, the selected leading blocks stay at time zero
    and unchanged. The same real observation conditions the policy as it
    samples each suffix in its original token positions. All complete paths
    are scored from the actual world-model history, and the planner executes
    the original shared prefix of the group with the lowest mean cost.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 prefix_parents=4, prefix_blocks=None, **kwargs):
        if not isinstance(candidates, int) or not 2 <= candidates <= 32:
            raise ValueError('clean-prefix planning requires 2 to 32 candidate slots')
        ordinary_count = (candidates + 1) // 2
        completion_count = candidates - ordinary_count
        if initial_candidates is not None and initial_candidates != ordinary_count:
            raise ValueError('clean-prefix planning reserves half the candidates for completions')
        if (not isinstance(prefix_parents, int) or not 1 <= prefix_parents <= completion_count
                or completion_count % prefix_parents):
            raise ValueError('completions must divide evenly across the chosen prefixes')
        super().__init__(policy_path, device, candidates=candidates,
                         initial_candidates=ordinary_count, **kwargs)
        if prefix_blocks is None:
            prefix_blocks = self.execute
        if not isinstance(prefix_blocks, int) or not self.execute <= prefix_blocks < self.generate:
            raise ValueError('the clean prefix must cover execution and leave a suffix')
        if self.consensus_top != 1:
            raise ValueError('clean-prefix planning selects by group score')
        self.prefix_blocks = prefix_blocks
        self.prefix_parents = prefix_parents
        self.completions_per_prefix = completion_count // prefix_parents
        self._completion_schedule = tuple(
            (torch.cat((torch.zeros_like(time[:prefix_blocks]), time[prefix_blocks:])),
             delta[prefix_blocks:])
            for time, delta in self._sampler_schedule if bool(delta[prefix_blocks:].any())
        )

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._parent_indices = None
        self._group_costs = None
        self.last_candidate_evaluations = 0

    def _complete(self, prefixes, context):
        count = len(prefixes)
        shape = (count, self.generate - self.prefix_blocks, self.policy.cfg.action_dim)
        suffix = torch.randn(shape, device=self.device, generator=self.generator) * self.temperature
        observations = context[None].expand(count, -1, -1)
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._completion_schedule:
                blocks = torch.cat((prefixes, suffix), dim=1)
                velocity = self.policy(observations, blocks, time.expand(count, -1)).float()
                suffix = suffix + delta[None, :, None] * velocity[:, self.prefix_blocks:]
        return torch.cat((prefixes, suffix), dim=1)

    def _search(self, context, goal, history, past):
        ordinary = self._decode(self._noise(self.initial_candidates), context)
        costs = self._score(ordinary, goal, history, past)
        self._parent_indices = costs.topk(self.prefix_parents, largest=False).indices
        parents = ordinary[self._parent_indices, :self.prefix_blocks]
        prefixes = parents.repeat_interleave(self.completions_per_prefix, dim=0)
        completed = self._complete(prefixes, context)
        completion_costs = self._score(completed, goal, history, past)
        groups = torch.cat((costs[self._parent_indices, None],
                            completion_costs.reshape(self.prefix_parents, -1)), dim=1)
        self._group_costs = groups.mean(dim=1)
        self.last_candidate_evaluations = len(ordinary) + len(completed)
        return torch.cat((ordinary, completed)), torch.cat((costs, completion_costs))

    def _select_candidate(self, blocks, costs):
        return int(self._parent_indices[self._group_costs.argmin()])
