"""Advance to adjacent visual references when observed progress supports it."""

from assignment.training.planning.agent import GoalPlanningAgent


class ReferencePlanningAgent(GoalPlanningAgent):
    """Terminal-scoring MPC with a relative observed subgoal check."""

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.typical_gap = None if self.gap is None else self.gap.median()

    def goal_index(self, z):
        index = self.index
        if index + 1 == len(self.goals):
            return index

        current, following = (z - self.goals[index:index + 2]).square().sum(-1)
        # A near-duplicate reference should not make the arrival radius vanish.
        floor = 0.5 * self.typical_gap
        reached = current <= self.tau * self.gap[index].clamp_min(floor)
        # A recovery may bring the hand closer to the next reference first.
        # Require reasonable absolute proximity because latent paths fold back.
        next_gap = self.gap[index + 1].clamp(min=floor, max=1.5 * self.typical_gap)
        matched_next = (following < 0.85 * current) & (following < 0.5 * next_gap)
        if reached | matched_next:
            self.index += 1
        return self.index
