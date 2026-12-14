"""Retry a missed subgoal after matching the recent observed latent path."""

from collections import deque

import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class PathRelocalizationPlanningAgent(TimedGoalPlanningAgent):
    """Allow a time-limited retry when the clock advances beyond observed progress.

    An ordered alignment of recent real observations to the supplied reference
    path can identify an earlier waypoint. The alignment changes the subgoal
    only. The inherited planner still draws, scores, and executes frozen-policy
    proposals from the actual observation context.
    """

    _observation_spacing = 4
    _observation_count = 5
    _advance_cost = .08

    def __init__(self, policy_path, device='cuda', retry_blocks=28, max_retries=2,
                 reference_window=6, match_margin=.20, **kwargs):
        if not isinstance(retry_blocks, int) or retry_blocks < 1:
            raise ValueError('retry_blocks must be a positive integer')
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError('max_retries must be a nonnegative integer')
        if not isinstance(reference_window, int) or reference_window < 1:
            raise ValueError('reference_window must be a positive integer')
        if not 0. < match_margin <= 1.:
            raise ValueError('match_margin must be greater than zero and at most one')
        self.retry_blocks = retry_blocks
        self.max_retries = max_retries
        self.reference_window = reference_window
        self.match_margin = match_margin
        super().__init__(policy_path, device, **kwargs)

    @torch.no_grad()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        history_length = 1 + (self._observation_count - 1) * self._observation_spacing
        self._observations = deque(maxlen=history_length)
        self._reference_path = None
        if self.max_retries and self.goals is not None:
            first = self._encode(np.asarray(init_frame)[None])
            self._reference_path = torch.cat((first, self.goals), dim=0)
            self._reference_scale = self.gap.median().clamp_min(1e-6)
        self._clock_advances = 0
        self._observation_block = 0
        self._resume_index = None
        self._retry_end = 0
        self._cooldown_until = 0
        self.relocalizations = 0

    @staticmethod
    def _alignment_costs(errors, advance_cost):
        """Minimum mean error for each reference endpoint in temporal order."""
        costs = errors[0]
        unreachable = costs.new_full((1,), float('inf'))
        for row in errors[1:]:
            advance = torch.cat((unreachable, costs[:-1] + advance_cost))
            costs = row + torch.minimum(costs, advance)
        return costs / len(errors)

    def _earlier_goal(self):
        if len(self._observations) < self._observations.maxlen or self.index == 0:
            return None

        # Reference zero is the initial frame, so an endpoint at reference j
        # suggests pursuing goal j next. The active goal's nominal predecessor
        # and the active goal are both reasonable endpoints without a retry.
        first = max(0, self.index - self.reference_window)
        references = self._reference_path[first:self.index + 2]
        observations = torch.stack(list(self._observations)[::self._observation_spacing])
        errors = (observations[:, None, :] - references).square().sum(-1) / self._reference_scale
        cost = self._alignment_costs(errors, self._advance_cost)
        earlier = cost[:-2]
        best, endpoint = earlier.min(dim=0)
        current = cost[-2:].min()
        margin = self.match_margin * current.clamp_min(1.)
        latest_earlier = errors[-1].gather(0, endpoint.reshape(1))[0]
        latest_current = errors[-1, -2:].min()
        if not bool((current - best > margin) & (latest_earlier < latest_current)):
            return None
        return first + int(endpoint)

    def _retry_goal(self, latent):
        previous = self.index
        GoalPlanningAgent.goal_index(self, latent)
        if self.index >= self._resume_index or self._observation_block >= self._retry_end:
            self.index = max(self.index, self._resume_index)
            self._resume_index = None
            self._goal_age = 1
            self._clock_advances = 0
            self._cooldown_until = self._observation_block + self.retry_blocks
        if self.index != previous:
            self.queue.clear()
        return self.index

    def goal_index(self, latent):
        if self._reference_path is None:
            return super().goal_index(latent)

        self._observation_block += 1
        self._observations.append(latent)
        if self._resume_index is not None:
            return self._retry_goal(latent)

        previous = self.index
        time_expired = (self.goal_timeout and self._goal_age >= self.goal_timeout and
                        previous + 1 < len(self.goals))
        active = super().goal_index(latent)
        if active != previous:
            missed = (time_expired and active == previous + 1 and
                      bool((latent - self.goals[previous]).square().sum() >= self.tau * self.gap[previous]))
            self._clock_advances = self._clock_advances + 1 if missed else 0

        # Recheck on a second unconfirmed clock advance or on a dead end at
        # the final waypoint. A cooldown and episode-wide cap bound retries.
        terminal_check = (active + 1 == len(self.goals) and self.goal_timeout and
                          self._goal_age >= self.goal_timeout and
                          self._goal_age % self._observation_spacing == 0)
        if (self.relocalizations >= self.max_retries or
                self._observation_block < self._cooldown_until or
                not (active != previous and self._clock_advances >= 2 or terminal_check)):
            return active

        earlier = self._earlier_goal()
        if earlier is None:
            return active
        self._resume_index, self.index = active, earlier
        self._retry_end = self._observation_block + self.retry_blocks
        self.relocalizations += 1
        self.queue.clear()
        return self.index
