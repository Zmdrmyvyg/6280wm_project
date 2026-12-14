"""Use executed history early and conditional completions after halfway."""

import torch

from assignment.training.data.cache import BLOCK_ACTION_DIM
from planners.frozen.executed_prefix_context_agent import ExecutedPrefixContextPlanningAgent
from planners.frozen.midpoint_then_clean_prefix_agent import MidpointThenCleanPrefixPlanningAgent


class HistoryThenCleanPrefixPlanningAgent(MidpointThenCleanPrefixPlanningAgent):
    """Combine the native executed-history and CleanPrefix searches.

    During the opening, the older real observation and two executed policy
    blocks condition eight proposals. All 32 proposals use the same future
    horizon. A confirmed halfway arrival switches to native CleanPrefix, which
    chooses among 16 fresh proposals and their 16 conditional completions.
    """

    def __init__(self, policy_path, device='cuda', history_candidates=8, n_steps=10, execute=2, lag=0, **kwargs):
        if (history_candidates, n_steps, execute, lag) != (8, 10, 2, 0):
            raise ValueError('history opening requires eight history proposals and ten synchronous policy calls')
        super().__init__(policy_path, device, n_steps=n_steps, execute=execute, lag=lag, **kwargs)
        if (self.candidates, self.initial_candidates, self.prefix_parents, self.prefix_blocks) != (32, 16, 4, 2):
            raise ValueError('late clean prefix requires 16 roots and 16 completions among four two-block prefixes')
        if (self.policy.cfg.context != 1 or self.encoder.cfg.context < 3 or self.generate != 16
                or self.policy.cfg.action_dim != BLOCK_ACTION_DIM or self.path_window > 14):
            raise ValueError('history opening requires the released planner architecture')

        self.history_candidates = history_candidates
        locked = torch.zeros((self.candidates, self.generate), device=self.device, dtype=torch.bool)
        locked[-history_candidates:, :2] = True
        self._locked_tokens = locked[..., None]
        self._history_schedule = tuple(
            (time.expand(self.candidates, -1).masked_fill(locked, 0.), delta)
            for time, delta in self._sampler_schedule
        )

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
        if self._confirmed_switch:
            return super()._search(context, goal, history, past)
        noise = self._noise(self.candidates)
        if self._goal_age >= 3 and len(history) >= 3 and past is not None and len(past) >= 2:
            blocks = ExecutedPrefixContextPlanningAgent._decode_with_history(self, noise, context, history[-3], past[-2:])
        else:
            blocks = self._decode(noise, context)
        self.last_candidate_evaluations = len(blocks)
        return blocks, self._score(blocks, goal, history, past)
