"""Evaluate conditional continuations of both fresh and history-based policy roots."""

from contextlib import nullcontext

import torch

from assignment.training.data.cache import BLOCK_ACTION_DIM
from planners.frozen.clean_prefix_agent import CleanPrefixPlanningAgent


class HistoryRootCompletionPlanningAgent(CleanPrefixPlanningAgent):
    """Preserve 16 fresh roots while evaluating history roots and completions."""

    def __init__(self, policy_path, device='cuda', history_roots=4, warm_roots=20, **kwargs):
        if (warm_roots, history_roots) not in ((20, 4), (20, 0), (16, 0)):
            raise ValueError('use 20 roots with or without history, or 16 fresh roots as the allocation control')
        super().__init__(policy_path, device, **kwargs)
        if (self.candidates, self.initial_candidates, self.prefix_parents, self.prefix_blocks) != (32, 16, 4, 2):
            raise ValueError('the registered allocation is 16 roots and 16 completions of two-block prefixes')
        if (self.generate != 16 or self.execute != 2 or self.lag != 0 or self.path_window > 14
                or self.policy.cfg.context != 1 or self.policy.cfg.action_dim != BLOCK_ACTION_DIM
                or self.encoder.cfg.context != 3):
            raise ValueError('the released policy and three-frame world-model context are required')
        self._history_rows = torch.arange(warm_roots, device=self.device) >= warm_roots - history_roots

    def _propose_aligned(self, noise, context, older, past, history_rows, prefixes=None):
        """Denoise free tokens and align all future actions to the current time."""
        count = len(noise)
        use_history = history_rows[:, None, None]
        observations = torch.where(use_history, older[None, None], context[None])
        # Match the fresh and history arms' noise on the same future blocks.
        blocks = torch.where(use_history, noise.roll(2, dims=1), noise)
        locked = torch.zeros_like(blocks[:, :, 0], dtype=torch.bool)
        if prefixes is not None:
            blocks[:, :2] = prefixes
            blocks[:, 2:4] = torch.where(use_history, prefixes, blocks[:, 2:4])
            locked[:, :2] = True
            locked[:, 2:4] = history_rows[:, None]
        blocks[:, :2] = torch.where(use_history, past[None], blocks[:, :2])
        locked[:, :2] |= history_rows[:, None]
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule:
                time = time.expand(count, -1).masked_fill(locked, 0.)
                velocity = self.policy(observations, blocks, time).float()
                updated = blocks + delta[None, :, None] * velocity
                blocks = torch.where(locked[:, :, None], blocks, updated)
        return torch.where(use_history, blocks[:, 2:], blocks[:, :-2])

    def _score(self, blocks, goal, history, past):
        if blocks.shape[1] == self.generate:
            return super()._score(blocks, goal, history, past)
        count, horizon = blocks.shape[:2]
        clipped = (blocks * self._action_std + self._action_mean).clamp(-1., 1.)
        normalized = (clipped - self._action_mean) / self._action_std
        actions = torch.cat((past[None].expand(count, -1, -1), normalized), dim=1)
        with self._autocast():
            predicted = self.encoder.rollout(history[None].expand(count, -1, -1),
                                             self.encoder.action_encoder(actions), horizon)
        return self._path_cost(predicted, goal)

    def _search(self, context, goal, history, past):
        if self._goal_age < 3 or len(history) != 3 or past is None or len(past) != 2:
            return super()._search(context, goal, history, past)
        older = (history[0] - self.z_mean) / self.z_std
        count = len(self._history_rows)
        noise = self._noise(count)
        roots = self._propose_aligned(noise, context, older, past, self._history_rows)
        costs = self._score(roots, goal, history, past)
        self._parent_indices = costs.topk(self.prefix_parents, largest=False).indices
        parents = self._parent_indices.repeat_interleave((self.candidates - count) // self.prefix_parents)
        completed = self._propose_aligned(self._noise(len(parents)), context, older, past,
                                          self._history_rows[parents], roots[parents, :2])
        completion_costs = self._score(completed, goal, history, past)
        groups = torch.cat((costs[self._parent_indices, None],
                            completion_costs.reshape(self.prefix_parents, -1)), dim=1)
        self._group_costs = groups.mean(dim=1)
        self.last_candidate_evaluations = len(roots) + len(completed)
        return torch.cat((roots, completed)), torch.cat((costs, completion_costs))
