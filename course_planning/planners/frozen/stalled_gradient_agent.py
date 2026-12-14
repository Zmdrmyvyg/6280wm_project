"""Use policy-noise gradients when actual waypoint progress stalls."""

from planners.frozen.gradient_noise_agent import GradientNoisePlanningAgent
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class StalledGradientPlanningAgent(GradientNoisePlanningAgent):
    """Keep independent policy proposals during progress and refine on plateaus.

    Waypoint distances come from real frozen-encoder observations. A plateau
    switches on the same bounded input-noise refinement and the same 32-slot
    accounting as the gradient planner. Ordinary progressing decisions use the
    original one-batch timed planner.
    """

    def __init__(self, policy_path, device='cuda', refine_after=8, progress_fraction=.07, **kwargs):
        if not isinstance(refine_after, int) or refine_after < 1 or not 0 < progress_fraction < 1:
            raise ValueError('invalid latent progress or refinement trigger')
        self.refine_after = refine_after
        self.progress_fraction = progress_fraction
        super().__init__(policy_path, device, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._observed_best = None
        self._flat_blocks = 0

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        raw_distance, gap = (latent - self.goals[current]).square().sum(), self.gap[current]
        distance = float(raw_distance / gap.clamp_min(1e-6))
        if current != previous or self._observed_best is None or self._observed_best - distance >= self.progress_fraction:
            self._observed_best = distance
            self._flat_blocks = 0
        else:
            self._flat_blocks += 1
        return current

    def _search(self, context, goal, history, past):
        if self._flat_blocks >= self.refine_after:
            return super()._search(context, goal, history, past)
        self._replans += 1
        proposals, costs = TimedGoalPlanningAgent._search(self, context, goal, history, past)
        self.last_candidate_evaluations = len(proposals)
        return proposals, costs
