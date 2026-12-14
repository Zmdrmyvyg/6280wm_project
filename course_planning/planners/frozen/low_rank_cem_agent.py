"""Recombine smooth modes of elite policy input noises across replans."""

import math

import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class LowRankCEMPlanningAgent(TimedGoalPlanningAgent):
    """Use rolling cross-entropy proposals in a small input-noise subspace.

    Fit a rank-weighted mean and a regularized covariance to independently
    sampled elites. At the next replan, shift that fit by the actual number of
    executed blocks and sample correlated common-control noise for some slots.
    Independent Gaussian noise fills the remaining slots and the orthogonal
    complement. Every proposal is decoded and scored in a single batch.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, recombined_candidates=12,
                 elite_count=6, temporal_modes=4, prior_fraction=.55, mean_weight=.8,
                 mode_scale=1.6, temperature=.35, execute=2, policy_amp=True, **kwargs):
        if not isinstance(candidates, int) or not 1 <= candidates <= 32:
            raise ValueError('candidates must be an integer from 1 to 32')
        if not isinstance(recombined_candidates, int) or not 0 <= recombined_candidates < candidates:
            raise ValueError('recombined_candidates must leave at least one independent proposal')
        if not isinstance(elite_count, int) or not 1 <= elite_count <= candidates - recombined_candidates:
            raise ValueError('elite_count must fit within the independent proposals')
        if not isinstance(temporal_modes, int) or temporal_modes < 1:
            raise ValueError('temporal_modes must be a positive integer')
        if not 0. <= prior_fraction <= 1. or not 0. <= mean_weight <= 1.:
            raise ValueError('prior_fraction and mean_weight must be between zero and one')
        if not 0. < mode_scale <= 3.:
            raise ValueError('mode_scale must be greater than zero and at most three')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         elite_count=elite_count, temperature=temperature, execute=execute,
                         policy_amp=policy_amp, **kwargs)
        if self.policy.cfg.action_dim != STRIDE * RAW_ACTION_DIM:
            raise ValueError('policy must use the released block representation')
        self.recombined_candidates = recombined_candidates
        self.mean_weight = mean_weight
        self.mode_scale = mode_scale
        self._prior_std = math.sqrt(prior_fraction)
        self._elite_std = math.sqrt(1. - prior_fraction)
        self._control_scale = math.sqrt(STRIDE)

        # Orthonormal low-frequency cosine modes across the forecast blocks.
        positions = torch.arange(self.generate, device=self.device, dtype=torch.float32) + .5
        modes = torch.arange(min(temporal_modes, self.generate), device=self.device)
        self._basis = torch.cos(math.pi / self.generate * positions[:, None] * modes)
        self._basis *= math.sqrt(2. / self.generate)
        self._basis[:, 0] /= math.sqrt(2.)
        ranks = torch.arange(self.elite_count, 0, -1, device=self.device, dtype=torch.float32)
        self._elite_weights = ranks / ranks.sum()

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._elite_common = None
        self._fit_goal = -1
        self._fit_at = 0
        self.last_recombined_count = 0

    def _compress(self, noise):
        shape = (len(noise), self.generate, STRIDE, RAW_ACTION_DIM)
        common = noise.reshape(shape).sum(dim=2) / self._control_scale
        return self._basis.T @ common

    def _recombine(self, noise, split):
        common = self._elite_common
        if split:
            # Clear modes beyond the end of the old forecast before fitting.
            common = torch.cat((common[:, split:], torch.zeros_like(common[:, :split])), dim=1)
        coefficients = self._basis.T @ common
        weights = self._elite_weights[:, None, None]
        mean = (weights * coefficients).sum(dim=0)
        deviations = (coefficients - mean) * weights.sqrt()
        mixing = torch.randn(len(noise), self.elite_count, device=self.device, generator=self.generator)
        covariance_sample = (mixing @ deviations.flatten(1)).reshape(len(noise), *mean.shape)
        prior = self._compress(noise)
        fitted = self.mode_scale * (self.mean_weight * mean + self._prior_std * prior
                                    + self._elite_std * covariance_sample)

        # Replace only the fitted subspace. All other noise stays unchanged.
        change = (self._basis @ (fitted - prior)) / self._control_scale
        return noise + change.repeat(1, 1, STRIDE)

    def _search(self, context, goal, history, past):
        noise = self._noise(self.candidates)
        advance = len(self.executed) - self._fit_at
        can_recombine = (self._elite_common is not None and self.index == self._fit_goal
                         and 0 < advance < self.generate)
        count = self.recombined_candidates if can_recombine else 0
        independent = self.candidates - count
        if count:
            noise = torch.cat((noise[:independent], self._recombine(noise[independent:], advance)), dim=0)
        blocks = self._decode(noise, context)
        costs = self._score(blocks, goal, history, past)
        self.last_recombined_count = count

        if self.recombined_candidates:
            elite = costs[:independent].topk(self.elite_count, largest=False, sorted=True).indices
            self._elite_common = self._basis @ self._compress(noise[elite])
            self._fit_goal = self.index
            self._fit_at = len(self.executed)
        return blocks, costs
