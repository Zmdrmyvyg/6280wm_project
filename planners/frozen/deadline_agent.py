"""Rank mirrored policy proposals against the released reference clock."""

import torch

from planners.frozen.antithetic_policy_agent import AntitheticPolicyPlanningAgent


class DeadlinePlanningAgent(AntitheticPolicyPlanningAgent):
    """Use eight-second waypoints with a soft preference for on-time arrival.

    Each decision rolls out a full sixteen blocks. At intermediate waypoints a
    linear, capped lateness cost favors progress within the current reference
    interval while allowing an especially good later prediction to win. The
    final waypoint always uses the ordinary closest-approach score.
    """

    _reference_blocks = 16

    def __init__(self, policy_path, device='cuda', deadline_weight=.20, candidates=32,
                 temperature=.35, execute=2, policy_amp=True, generate=16, **kwargs):
        if not 0. <= deadline_weight <= 1.:
            raise ValueError('deadline_weight must be between zero and one')
        if generate != self._reference_blocks:
            raise ValueError('deadline scoring requires a full 16-block rollout')
        self.deadline_weight = deadline_weight
        super().__init__(policy_path, device, candidates=candidates, temperature=temperature,
                         execute=execute, policy_amp=policy_amp, generate=generate,
                         goal_timeout=0, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._observation_block = 0
        self._blocks_remaining = self._reference_blocks
        self._typical_gap = self.gap.median().clamp_min(1e-6) if self.gap is not None else None

    def goal_index(self, latent):
        waypoint, elapsed = divmod(self._observation_block, self._reference_blocks)
        active = min(waypoint, len(self.goals) - 1)
        if active != self.index:
            self.queue.clear()
        self.index = active
        self._blocks_remaining = self._reference_blocks - elapsed
        self._observation_block += 1
        return active

    def _path_cost(self, prediction, goal):
        if not self.deadline_weight or self.index == len(self.goals) - 1:
            return super()._path_cost(prediction, goal)

        distance = (prediction.float() - goal).square().sum(-1)
        steps = torch.arange(1, prediction.shape[1] + 1, device=prediction.device)
        late = ((steps - self._blocks_remaining) / self.generate).clamp(0., 1.)
        gap = self.gap[self.index].clamp_max(2. * self._typical_gap)
        distance = distance + self.deadline_weight * gap * late
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        return torch.lerp(distance.amin(-1), terminal, self.terminal_weight)
