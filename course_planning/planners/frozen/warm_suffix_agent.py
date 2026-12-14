"""Resample a verified previous policy suffix from the current observation."""

from contextlib import nullcontext
from typing import NamedTuple

import torch

from assignment.training.data.cache import STRIDE
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class _Continuation(NamedTuple):
    reference: int
    start_block: int
    start_latent: torch.Tensor
    endpoint: torch.Tensor
    suffix: torch.Tensor


class WarmSuffixPlanningAgent(TimedGoalPlanningAgent):
    """Use some proposal slots to denoise a successful plan's future blocks again."""

    def __init__(self, policy_path, device='cuda', *, candidates=32, initial_candidates=None,
                 generate=16, execute=2, n_steps=10, lag=0, temperature=.35, policy_amp=True,
                 consensus_top=1, warm_candidates=8, log_warm=False, **kwargs):
        if candidates != 32 or initial_candidates not in (None, 32):
            raise ValueError('warm suffix requires exactly one 32-trajectory batch')
        if (generate, execute, n_steps, lag, consensus_top) != (16, 2, 10, 0, 1):
            raise ValueError('warm suffix uses 16 blocks, two executed blocks, and ten synchronous policy calls')
        if warm_candidates not in (0, 8):
            raise ValueError('warm_candidates must be 8, or 0 for the native timed comparison')
        self.warm_candidates = warm_candidates
        self.log_warm = log_warm
        self.warm_time = .40
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         generate=generate, execute=execute, n_steps=n_steps, lag=lag, temperature=temperature,
                         policy_amp=policy_amp, consensus_top=consensus_top, **kwargs)
        self._warm_scale = torch.ones((candidates, generate), device=self.device, dtype=torch.float32)
        if warm_candidates:
            self._warm_scale[-warm_candidates:, :generate - execute] = self.warm_time

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._continuation = self._forecast = None
        self._warm_active = False
        self._episode_seed = seed
        self._typical_gap = self.gap.median() if self.gap is not None else None

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        if current != previous:
            self._continuation = None
        return current

    @staticmethod
    def can_resume(initial, endpoint, actual, goal, scale):
        displacement = (endpoint - initial).square().sum()
        forecast_error = (actual - endpoint).square().sum()
        observed_gain = (initial - goal).square().sum() - (actual - goal).square().sum()
        allowable_error = torch.minimum(.12 * scale, .25 * displacement)
        return bool(torch.isfinite(displacement) & torch.isfinite(forecast_error) & torch.isfinite(observed_gain)
                    & (displacement >= .02 * scale) & (forecast_error <= allowable_error)
                    & (observed_gain >= .02 * scale))

    def _decode_reconditioned(self, noise, context, continuation):
        count = self.warm_candidates
        horizon = self.generate - self.execute
        if (not count or noise.shape[:2] != (self.candidates, self.generate)
                or continuation.shape != noise[0, :horizon].shape):
            raise ValueError('a warm start requires the untouched unexecuted suffix')
        context = context[None].expand(len(noise), -1, -1)
        actions = noise.clone()
        # These are noised inputs. Every warm action token receives ten
        # updates from the original frozen policy before it can be emitted.
        actions[-count:, :horizon] = torch.lerp(continuation, actions[-count:, :horizon], self.warm_time)
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule:
                velocity = self.policy(context, actions, time * self._warm_scale).float()
                actions = actions + (delta * self._warm_scale)[..., None] * velocity
        return actions

    def _search(self, context, goal, history, past):
        self._warm_active = False
        saved = self._continuation
        if (self.warm_candidates and saved is not None and saved.reference == self.index
                and saved.start_block + self.execute == len(self.executed)):
            scale = self.gap[self.index].maximum(.25 * self._typical_gap).clamp_min(1e-6)
            self._warm_active = self.can_resume(saved.start_latent, saved.endpoint, history[-1], goal, scale)
        if not self._warm_active:
            return super()._search(context, goal, history, past)
        proposals = self._decode_reconditioned(self._noise(self.candidates), context, saved.suffix)
        return proposals, self._score(proposals, goal, history, past)

    def _path_cost(self, prediction, goal):
        costs = super()._path_cost(prediction, goal)
        if self.warm_candidates:
            self._forecast = prediction[:, self.execute - 1].detach()
        return costs

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        if self.warm_candidates:
            self._continuation = _Continuation(
                self.index, len(self.executed), self.frames[-1].clone(), self._forecast[best].float().clone(),
                blocks[best, self.execute:].detach().clone())
            self._forecast = None
            if self._warm_active and self.log_warm:
                picked = int(best >= self.candidates - self.warm_candidates)
                print(f'Warm suffix seed={self._episode_seed} controls={STRIDE * len(self.executed)} '
                      f'reference={self.index} selected={picked}', flush=True)
        return best
