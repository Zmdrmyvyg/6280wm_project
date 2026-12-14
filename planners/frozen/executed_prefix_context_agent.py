"""Use executed policy actions as clean history for new proposals."""

from contextlib import nullcontext

import torch

from assignment.training.data.cache import BLOCK_ACTION_DIM
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ExecutedPrefixContextPlanningAgent(TimedGoalPlanningAgent):
    """Condition some proposals on an older observation and its executed actions."""

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 history_candidates=8, temperature=.35, execute=2, n_steps=10, lag=0,
                 policy_amp=True, **kwargs):
        if candidates != 32 or initial_candidates not in (None, 32):
            raise ValueError('executed-prefix context requires one batch of 32 trajectories')
        if not isinstance(history_candidates, int) or history_candidates not in (0, 8):
            raise ValueError('history_candidates must be 8, or 0 for the horizon-matched control')
        if execute != 2 or n_steps != 10 or lag != 0:
            raise ValueError('executed-prefix context uses two executed blocks and ten synchronous policy calls')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         temperature=temperature, execute=execute, n_steps=n_steps, lag=lag,
                         policy_amp=policy_amp, **kwargs)
        if self.policy.cfg.context != 1 or self.encoder.cfg.context < 3:
            raise ValueError('executed-prefix context needs a one-frame policy and at least three real frames')
        if self.generate != 16 or self.policy.cfg.action_dim != BLOCK_ACTION_DIM or self.path_window > 14:
            raise ValueError('executed-prefix context requires released 16-block actions and a scoring window up to 14')
        self.history_candidates = history_candidates
        if history_candidates:
            locked = torch.zeros((candidates, self.generate), device=self.device, dtype=torch.bool)
            locked[-history_candidates:, :2] = True
            self._locked_tokens = locked[..., None]
            self._history_schedule = tuple(
                (time.expand(candidates, -1).masked_fill(locked, 0.), delta)
                for time, delta in self._sampler_schedule
            )

    def _decode_with_history(self, noise, context, older, past):
        count = self.history_candidates
        observations = context[None].expand(self.candidates, -1, -1).clone()
        observations[-count:, 0] = (older - self.z_mean) / self.z_std
        blocks = noise
        blocks[-count:, :2] = past
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._history_schedule:
                velocity = self.policy(observations, blocks, time).float()
                updated = blocks + delta[None, :, None] * velocity
                blocks = torch.where(self._locked_tokens, blocks, updated)
        # The past actions condition the policy. Only future blocks can enter
        # scoring or execution, and every proposal has the same future length.
        return torch.cat((blocks[:-count, :-2], blocks[-count:, 2:]), dim=0)

    def _score(self, blocks, goal, history, past):
        if blocks.shape[1] == self.generate:
            return super()._score(blocks, goal, history, past)
        count, horizon = blocks.shape[:2]
        clipped = (blocks * self._action_std + self._action_mean).clamp(-1., 1.)
        normalized = (clipped - self._action_mean) / self._action_std
        actions = torch.cat((past[None].expand(count, -1, -1), normalized), dim=1)
        with self._autocast():
            predicted = self.encoder.rollout(history[None].expand(count, -1, -1),
                                             self.encoder.action_encoder(actions), horizon)
        return self._path_cost(predicted, goal)

    def _search(self, context, goal, history, past):
        # The clock starts at one on reference arrival or timeout, so age
        # three means both preceding actions were selected for this reference.
        if self._goal_age < 3 or len(history) < 3 or past is None or len(past) < 2:
            return super()._search(context, goal, history, past)
        noise = self._noise(self.candidates)
        if self.history_candidates:
            blocks = self._decode_with_history(noise, context, history[-3], past[-2:])
        else:
            blocks = self._decode(noise, context)[:, :-2]
        return blocks, self._score(blocks, goal, history, past)
