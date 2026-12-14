"""Plan using a coarser selection of the released visual waypoints."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ReferenceStridePlanningAgent(TimedGoalPlanningAgent):
    """Keep the first and final reference and sample intervening references.

    Dense reference images can encode transient hand poses that do not need to
    be reached before the next manipulation. This uses fewer of the supplied
    waypoints and more time for each one. The policy and scoring are unchanged.
    """

    def __init__(self, policy_path, device='cuda', reference_stride=2, goal_timeout=32, **kwargs):
        if not isinstance(reference_stride, int) or reference_stride < 1:
            raise ValueError('reference stride must be a positive integer')
        self.reference_stride = reference_stride
        super().__init__(policy_path, device, goal_timeout=goal_timeout, **kwargs)

    @torch.no_grad()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and len(goal_frames) > 1:
            chosen = list(range(0, len(goal_frames) - 1, self.reference_stride))
            chosen.append(len(goal_frames) - 1)
            goal_frames = [goal_frames[index] for index in chosen]
        super().reset(goal_frames, init_frame, seed)
