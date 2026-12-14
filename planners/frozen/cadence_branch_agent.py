"""Consider a later reference frame near the middle placement phases."""

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class CadenceBranchPlanningAgent(TimedGoalPlanningAgent):
    """Try a nearby goal when the shared forecast shows no sustained arrival at the active goal."""

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 branch_after=8, temperature=.35, execute=2, policy_amp=True,
                 consensus_top=1, **kwargs):
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('cadence branching requires one shared candidate batch')
        if consensus_top != 1:
            raise ValueError('cadence branching requires consensus_top=1')
        if not isinstance(branch_after, int) or branch_after < 1:
            raise ValueError('branch_after must be a positive observation count')
        self.branch_after = branch_after
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         temperature=temperature, execute=execute, policy_amp=policy_amp,
                         consensus_top=consensus_top, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._phase_ends = {}
        self._branch_target = None
        self._branch_observations = 0
        if self.goals is None:
            return
        # The final demonstration frame may be off cadence. Divide the preceding
        # sequence into four parts and use a three-frame window at the middle cuts.
        terminal = len(self.goals) - 1
        second = terminal * 2 // 4 - 1
        third = terminal * 3 // 4 - 1
        if second < 1 or third - second < 3 or third + 1 >= terminal:
            return
        for center in (second, third):
            for active in (center - 1, center):
                self._phase_ends[active] = center + 1

    def _set_branch_target(self, target):
        if target != self._branch_target:
            self._branch_observations = 0
        self._branch_target = target

    def _supports_target(self, distances, target):
        tolerance = self.tau * self.gap[target]
        target_distance = distances[..., -1]
        skipped_distance = distances[..., :-1].amin(dim=-1)
        return (target_distance < tolerance) & (target_distance + .10 * tolerance < skipped_distance)

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        if current != previous:
            self._set_branch_target(None)
        elif self._branch_target is not None:
            target = self._branch_target
            distances = (self.goals[current:target + 1] - latent).square().sum(dim=-1)
            if self._supports_target(distances, target):
                self._branch_observations += 1
            else:
                self._branch_observations = 0
            if self._branch_observations >= 2:
                self.index = target
                self._goal_age = 1
                self.queue.clear()
                self._set_branch_target(None)
        return self.index

    def _path_cost(self, prediction, goal):
        active = self.index
        end = self._phase_ends.get(active)
        within_clock = not self.goal_timeout or self._goal_age + 2 <= self.goal_timeout
        if end is not None and self._goal_age >= self.branch_after and within_clock and prediction.shape[1] >= 2:
            references = self.goals[active:end + 1]
            distances = (prediction.float().unsqueeze(-2) - references).square().sum(dim=-1)
            arrival = distances[..., 0] < self.tau * self.gap[active]
            if not (arrival[:, :-1] & arrival[:, 1:]).any():
                for target in range(active + 1, end + 1):
                    supported = self._supports_target(distances[..., :target - active + 1], target)
                    confirmed = (supported[:, :-1] & supported[:, 1:]).any(dim=-1)
                    if confirmed.any():
                        self._set_branch_target(target)
                        costs = super()._path_cost(prediction, self.goals[target])
                        return costs.masked_fill(~confirmed, float('inf'))
        self._set_branch_target(None)
        return super()._path_cost(prediction, goal)
