"""Reacquire a missed waypoint using the ordinary frozen-policy proposals."""

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class LatentBacktrackPlanningAgent(TimedGoalPlanningAgent):
    """Backtrack after a timeout followed by a plateau in actual observations.

    A timeout can advance the reference past a missed pickup. When the current
    waypoint stalls, the existing rollout batch probes recently timed-out
    waypoints. A reachable earlier waypoint temporarily becomes the objective.
    After real reacquisition, replay its successors in sequence. Each skipped
    waypoint gets one recovery attempt per episode.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 stall_blocks=10, recover_blocks=12, recover_horizon=8, lookback=3,
                 progress_fraction=.08, forecast_fraction=.20, **kwargs):
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('backtracking requires a single shared candidate batch')
        if not 2 <= candidates <= 32:
            raise ValueError('backtracking needs between two and 32 ranked candidates')
        if not all(isinstance(value, int) and value > 0 for value in
                   (stall_blocks, recover_blocks, recover_horizon, lookback)):
            raise ValueError('stall and recovery lengths must be positive integers')
        if not 0. < progress_fraction <= forecast_fraction < 1.:
            raise ValueError('invalid observed and forecast progress thresholds')
        super().__init__(policy_path, device, candidates=candidates,
                         initial_candidates=candidates, **kwargs)
        self.stall_blocks = stall_blocks
        self.recover_blocks = recover_blocks
        self.recover_horizon = min(recover_horizon, self.generate)
        if self.recover_horizon < self.path_window:
            raise ValueError('recovery horizon must cover the path scoring window')
        self.lookback = lookback
        self.progress_fraction = progress_fraction
        self.forecast_fraction = forecast_fraction

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._missed = set()
        self._attempted = set()
        self._returning_to = None
        self._return_age = 0
        self._stalled = 0
        self._observed_low = None
        self._observed = None
        self._gap_floor = 1e-6 if self.gap is None else max(1e-6, .25 * float(self.gap.median()))

    def _finish_return(self, reacquired):
        if reacquired:
            self.index = self._returning_to + 1
        self._returning_to = None
        self._return_age = 0
        self._stalled = 0
        self._observed_low = None
        self._goal_age = 0
        self.queue.clear()

    def goal_index(self, latent):
        self._observed = latent
        if self._returning_to is not None:
            recovery = self._returning_to
            self._return_age += 1
            error = (latent - self.goals[recovery]).square().sum()
            reacquired = bool(error < self.tau * self.gap[recovery])
            if not reacquired and self._return_age < self.recover_blocks:
                return recovery
            self._finish_return(reacquired)

        previous = self.index
        goal = super().goal_index(latent)
        if goal > previous:
            earlier = (self.goals[previous:goal] - latent).square().sum(dim=-1)
            # The timed parent can skip a reference even when its arrival
            # predicate is false. Track only these unverified advances.
            skipped = (earlier >= self.tau * self.gap[previous:goal]).tolist()
            self._missed.update(previous + offset for offset, missed in enumerate(skipped) if missed)
            self._observed_low = None
        error = float((latent - self.goals[goal]).square().sum())
        scale = max(float(self.gap[goal]), self._gap_floor)
        if self._observed_low is None or self._observed_low - error >= self.progress_fraction * scale:
            self._observed_low = error
            self._stalled = 0
        else:
            self._stalled += 1
        return goal

    def _path_cost(self, prediction, goal):
        if self._returning_to is not None:
            return super()._path_cost(prediction[:, :self.recover_horizon], goal)
        if self._stalled >= self.stall_blocks:
            for index in range(self.index - 1, max(-1, self.index - self.lookback - 1), -1):
                if index not in self._missed or index in self._attempted:
                    continue
                target = self.goals[index]
                start = (self._observed - target).square().sum()
                gap = self.gap[index]
                costs = super()._path_cost(prediction[:, :self.recover_horizon], target)
                threshold = self.forecast_fraction * start.maximum(gap).clamp_min(self._gap_floor)
                if bool((start >= self.tau * gap) & (start - costs.min() >= threshold)):
                    self._returning_to = index
                    self._attempted.add(index)
                    return costs
        return super()._path_cost(prediction, goal)
