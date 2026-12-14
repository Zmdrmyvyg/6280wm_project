"""Add an episode-local direction of task progress to the latent waypoint score."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ReferenceProgressPlanningAgent(TimedGoalPlanningAgent):
    """Prefer predictions that advance along the supplied reference sequence.

    The ordinary subgoal cost can favor reaching a particular hand pose. An
    additional bounded score compares motion to the direction between early
    and late reference embeddings. Averaging several supplied images at each
    end reduces dependence on a single view of the hand. The reference
    direction is an analytic difference of the released encoder's outputs.
    """

    def __init__(self, policy_path, device='cuda', progress_weight=.35, reference_window=4,
                 first_progress_goal=1, **kwargs):
        if not 0 <= progress_weight <= 1:
            raise ValueError('progress weight must be in [0, 1]')
        if not isinstance(reference_window, int) or reference_window < 1:
            raise ValueError('reference window must be positive')
        if not isinstance(first_progress_goal, int) or first_progress_goal < 0:
            raise ValueError('first progress goal must be nonnegative')
        self.progress_weight = progress_weight
        self.reference_window = reference_window
        self.first_progress_goal = first_progress_goal
        super().__init__(policy_path, device, **kwargs)

    @torch.no_grad()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._progress_direction = None
        if self.goals is None or len(self.goals) < 3 or not self.progress_weight:
            return
        count = min(self.reference_window, len(self.goals) // 2)
        change = self.goals[-count:].mean(0) - self.goals[:count].mean(0)
        scale = change.norm()
        if scale > 1e-5:
            self._progress_direction = change / scale
            projected_steps = ((self.goals[1:] - self.goals[:-1]) @ self._progress_direction).abs()
            self._progress_scale = projected_steps.mean().clamp_min(.10 * self.gap.mean().sqrt()).clamp_min(1e-5)

    def _path_cost(self, prediction, goal):
        if self._progress_direction is None or self.index < self.first_progress_goal:
            return super()._path_cost(prediction, goal)
        path = prediction.float()
        distance = (path - goal).square().sum(-1)
        progress = ((path - self.frames[-1]) @ self._progress_direction / self._progress_scale).tanh()
        gap = torch.maximum(self.gap[self.index], .25 * self.gap.mean())
        distance = distance - self.progress_weight * gap * progress
        terminal = distance[:, -1]
        if self.path_window > 1:
            distance = distance.unfold(-1, self.path_window, 1).mean(-1)
        return torch.lerp(distance.amin(-1), terminal, self.terminal_weight)
