"""Down-weight reference variation that remains after removing color."""

import torch

from planners.frozen.appearance_cost_agent import AppearanceCostPlanningAgent
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ChromaGoalPlanningAgent(TimedGoalPlanningAgent):
    """Rank policy outputs with less weight on achromatic reference motion.

    The frozen encoder processes both the supplied goal images and desaturated
    copies. An episode-local orthogonal basis describes the dominant changes
    across desaturated goals. This score discounts the error projected into
    that basis, which can include moving hand appearance. It retains the normal
    goal encoding and real observation path, and uses no geometry or extra
    model.
    """

    def __init__(self, policy_path, device='cuda', achromatic_rank=5, achromatic_discount=.65, **kwargs):
        if not isinstance(achromatic_rank, int) or achromatic_rank < 0 or not 0 <= achromatic_discount <= 1:
            raise ValueError('invalid achromatic rank or discount')
        self.achromatic_rank = achromatic_rank
        self.achromatic_discount = achromatic_discount
        super().__init__(policy_path, device, **kwargs)

    @torch.no_grad()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._achromatic_basis = None
        if goal_frames is None or len(goal_frames) < 2 or not self.achromatic_rank:
            return
        achromatic = self._encode(AppearanceCostPlanningAgent._desaturate(goal_frames))
        changes = achromatic[1:] - achromatic[:-1]
        _, strengths, basis = torch.linalg.svd(changes, full_matrices=False)
        reliable = min(self.achromatic_rank, int((strengths > 1e-5).sum()))
        if reliable:
            self._achromatic_basis = basis[:reliable].mT.contiguous()

    def _path_cost(self, prediction, goal):
        if self._achromatic_basis is None:
            return super()._path_cost(prediction, goal)
        error = prediction.float() - goal
        normal = error.square().sum(-1)
        achromatic = (error @ self._achromatic_basis).square().sum(-1)
        distance = (normal - self.achromatic_discount * achromatic).clamp_min(0.)
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        return torch.lerp(distance.amin(-1), terminal, self.terminal_weight)
