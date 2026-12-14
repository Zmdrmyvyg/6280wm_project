"""Continue a previous winning policy plan with a newly sampled policy tail."""

from contextlib import nullcontext

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class PolicyTailContinuationPlanningAgent(TimedGoalPlanningAgent):
    """Reuse unchanged policy blocks after real progress and sample a new tail.

    At a continuation decision the budget includes fresh complete trajectories,
    one forecast of the remembered suffix from the actual history, and one
    complete continuation after the policy fills its tail. The fill is generated
    from the predicted observation at the end of the suffix. The same frozen
    world model scores complete candidates from the real observation history.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, progress_fraction=.02,
                 max_reuse=3, **kwargs):
        if not isinstance(candidates, int) or not 3 <= candidates <= 32:
            raise ValueError('continuation requires 3 to 32 candidate slots')
        if not 0 <= progress_fraction < 1 or not isinstance(max_reuse, int) or max_reuse < 0:
            raise ValueError('invalid progress or reuse limit')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates, **kwargs)
        if self.execute >= self.generate:
            raise ValueError('the policy must generate more blocks than it executes')
        if max_reuse and self.consensus_top >= candidates:
            raise ValueError('consensus must fit the complete candidates after a prefix evaluation')
        self.progress_fraction = progress_fraction
        self.max_reuse = max_reuse

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._suffix = None
        self._previous_index = -1
        self._previous_distance = None
        self._reuse_run = 0
        self._fresh_count = 0
        self.last_candidate_evaluations = 0

    def _tail(self, history, past):
        controls = (self._suffix * self._action_std + self._action_mean).clamp(-1., 1.)
        controls = (controls - self._action_mean) / self._action_std
        if past is not None:
            controls = torch.cat((past, controls), dim=0)
        with self._autocast():
            rollout = self.encoder.rollout(history[None], self.encoder.action_encoder(controls[None]), len(self._suffix))
        context = torch.cat((history[None], rollout.float()), dim=1)[:, -self.policy.cfg.context:]
        context = (context - self.z_mean) / self.z_std
        tail = self._noise(1)[:, :self.execute]
        updates = self.n_steps + (self.execute - 1) * min(self.n_steps, self.lag)
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule[:updates]:
                velocity = self.policy(context, tail, time[None, :self.execute]).float()
                tail = tail + delta[None, :self.execute, None] * velocity
        return tail[0]

    def _search(self, context, goal, history, past):
        distance = float((history[-1] - goal).square().sum() / self.gap[self.index].clamp_min(1e-6))
        eligible = (self._suffix is not None and self._previous_index == self.index and
                    self._reuse_run < self.max_reuse and self._previous_distance - distance >= self.progress_fraction)
        self._previous_index = self.index
        self._previous_distance = distance
        self._fresh_count = self.candidates - 2 * int(eligible)
        proposals = self._decode(self._noise(self._fresh_count), context)
        if eligible:
            continued = torch.cat((self._suffix, self._tail(history, past)), dim=0)
            proposals = torch.cat((proposals, continued[None]), dim=0)
        self.last_candidate_evaluations = len(proposals) + int(eligible)
        return proposals, self._score(proposals, goal, history, past)

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        self._reuse_run = self._reuse_run + 1 if best >= self._fresh_count else 0
        self._suffix = blocks[best, self.execute:].clone()
        return best
