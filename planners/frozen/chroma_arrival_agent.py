"""Confirm a latent subgoal arrival using frozen chromatic features."""

import torch

from planners.frozen.appearance_cost_agent import AppearanceCostPlanningAgent
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ChromaArrivalPlanningAgent(TimedGoalPlanningAgent):
    """Require agreement when the supplied subgoal changes chromatic appearance.

    Encode a frame normally and after desaturation to isolate a chromatic
    response in the frozen representation. An ordinary arrival can be delayed
    when this response still resembles the previous subgoal. Timeouts keep the
    episode moving. This checks appearance without recovering box positions or
    replacing the policy and world-model action search.
    """

    def __init__(self, policy_path, device='cuda', chroma_margin=.15, minimum_chroma_change=.05, **kwargs):
        if chroma_margin < 0 or minimum_chroma_change < 0:
            raise ValueError('chroma change and tolerance must be nonnegative')
        self.chroma_margin = chroma_margin
        self.minimum_chroma_change = minimum_chroma_change
        super().__init__(policy_path, device, **kwargs)

    @torch.no_grad()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._chroma_refs = None
        self._chroma_previous = None
        self._chroma_gap = None
        self.vetoes = 0
        if goal_frames is not None:
            gray_goals = AppearanceCostPlanningAgent._desaturate(goal_frames)
            self._chroma_refs = self.goals - self._encode(gray_goals)
            start = init_frame[None]
            gray_start = AppearanceCostPlanningAgent._desaturate(start)
            chroma_start = self._encode(start) - self._encode(gray_start)
            self._chroma_previous = torch.cat((chroma_start, self._chroma_refs[:-1]), 0)
            self._chroma_gap = (self._chroma_refs - self._chroma_previous).square().sum(-1)

    def step(self, frame):
        self._current_rgb = frame
        return super().step(frame)

    def goal_index(self, latent):
        previous = self.index
        chroma = None
        while self.index + 1 < len(self.goals):
            if (latent - self.goals[self.index]).square().sum() >= self.tau * self.gap[self.index]:
                break
            delta = self._chroma_gap[self.index]
            if delta >= self.minimum_chroma_change * self.gap[self.index] and delta > 1e-6:
                if chroma is None:
                    gray = AppearanceCostPlanningAgent._desaturate(self._current_rgb[None])
                    chroma = latent - self._encode(gray)[0]
                current_error = (chroma - self._chroma_refs[self.index]).square().sum()
                previous_error = (chroma - self._chroma_previous[self.index]).square().sum()
                if current_error > previous_error + self.chroma_margin * delta:
                    self.vetoes += 1
                    break
            self.index += 1
        if self.index != previous:
            self._goal_age = 0
        self._goal_age += 1
        if self.goal_timeout and self._goal_age > self.goal_timeout and self.index + 1 < len(self.goals):
            self.index += 1
            self._goal_age = 1
        if self.index != previous:
            self.queue.clear()
        return self.index
