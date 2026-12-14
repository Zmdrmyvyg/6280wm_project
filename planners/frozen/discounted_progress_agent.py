"""Give earlier predicted progress more weight when ranking policy paths."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class DiscountedProgressPlanningAgent(TimedGoalPlanningAgent):
    """Rank the best improvement over the real starting waypoint distance.

    Discount improvement that appears only late in an imagined rollout. The
    per-path peak still allows an earlier waypoint arrival to count, while a
    distant transient has less influence on the first blocks to be executed.
    A terminal discount of one leaves the ordinary closest-point score intact.
    """

    def __init__(self, policy_path, device='cuda', terminal_discount=.72, **kwargs):
        if not 0 < terminal_discount <= 1:
            raise ValueError('terminal discount must be in (0, 1]')
        super().__init__(policy_path, device, **kwargs)
        self.terminal_discount = terminal_discount

    def _path_cost(self, prediction, goal):
        if self.terminal_discount == 1:
            return super()._path_cost(prediction, goal)
        distances = (prediction.float() - goal).square().sum(-1)
        if self.path_window > 1:
            distances = distances.unfold(-1, self.path_window, 1).mean(-1)
        start = (self.frames[-1] - goal).square().sum()
        times = torch.linspace(0., 1., distances.shape[-1], device=self.device)
        discount = self.terminal_discount ** times
        improvement = start - distances
        reward = torch.where(improvement > 0, improvement * discount, improvement)
        return -torch.lerp(reward.amax(-1), reward[:, -1], self.terminal_weight)
