"""Replan with a warm candidate from the last selected action chunk."""

import torch

from .trajectory import TrajectoryPlanningAgent


class ContinuationPlanningAgent(TrajectoryPlanningAgent):
    """Keep a shifted plan in contention and rescore it on each new observation."""

    def __init__(self, policy_path, device='cuda', *, execute=1, max_reuse=4, **kwargs):
        if execute != 1:
            raise ValueError('continuation requires execute=1')
        if not isinstance(max_reuse, int) or max_reuse < 1:
            raise ValueError('max_reuse must be a positive integer')
        super().__init__(policy_path, device, execute=execute, **kwargs)
        if self.generate < 2:
            raise ValueError('continuation requires generate >= 2')
        self.max_reuse = max_reuse
        # Zero raw action holds the current actuator targets.
        self._hold = torch.as_tensor(-self.a_mean / self.a_std, device=device)[None]

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._previous_plan = None
        self._consecutive_reuses = 0
        self.continuation_proposed = 0
        self.continuation_selected = 0

    def _plan(self, policy_context):
        blocks = self._sample_candidates(policy_context)
        if self._previous_plan is not None and self._consecutive_reuses < self.max_reuse:
            warm_plan = torch.cat([self._previous_plan[1:], self._hold], dim=0)
            blocks = torch.cat([blocks, warm_plan[None]], dim=0)
            self.continuation_proposed += 1

        best = self._best_candidate(blocks)
        chosen = blocks[best]
        if best == self.candidates:
            self.continuation_selected += 1
            self._consecutive_reuses += 1
        else:
            self._consecutive_reuses = 0
        self._previous_plan = chosen.clone()
        return chosen

    def episode_diagnostics(self):
        return {
            'continuation_proposed': self.continuation_proposed,
            'continuation_selected': self.continuation_selected,
        }
