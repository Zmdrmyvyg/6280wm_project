"""Planning-track samplers adapted to the branch's goal policy and Fourier model."""
from pathlib import Path

import numpy as np
import torch

from dinowm_baseline.pipeline_agent import PolicyAgent, load_fourier
from policy.agent import planning_clock


VARIANTS = ('midpoint', 'timed', 'clean_prefix', 'antithetic', 'antithetic_feedback')
MIRRORED = ('antithetic', 'antithetic_feedback')


def validate_budget(variant, candidates):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown transfer planner {variant}')
    if type(candidates) is not int or not 1 <= candidates <= 32:
        raise ValueError('Transfer planners take 1 to 32 candidates')
    if variant in MIRRORED and candidates % 2:
        raise ValueError('Antithetic pairs require an even candidate count')
    if variant == 'clean_prefix' and candidates % 8:
        raise ValueError('CleanPrefix needs 8, 16, 24 or 32 candidates to split across four parents')


class TransferPlanner(PolicyAgent):
    """Score the closest approach to the active reference before its deadline."""

    def __init__(self, repo, variant, device='cuda', path=None, noise=.3, cache_antithetic=False,
                 candidates=32):
        validate_budget(variant, candidates)
        self.candidates = candidates
        super().__init__(repo, device, path)
        if self.lag != 0 or self.n_steps != 10:
            raise ValueError('Expected the branch 10-evaluation, lag-zero schedule')
        self.variant = variant
        self.noise = noise
        self.fm = load_fourier(Path(repo)/'checkpoints/wm.pt', device)
        for key in ('z_mean', 'z_std'):
            torch.testing.assert_close(getattr(self.fm, key), getattr(self, key), atol=1e-6, rtol=1e-6)
        self.action_mean = torch.as_tensor(self.a_mean, device=device)
        self.action_std = torch.as_tensor(self.a_std, device=device)
        intervals = self.n_steps // 2 if variant == 'midpoint' else self.n_steps
        times = 1 - torch.arange(intervals + 1, device=device, dtype=torch.float32) / intervals
        self.schedule = tuple(zip(times[:-1].unbind(), times[1:].unbind()))
        self.cached_decoder = None
        if cache_antithetic:
            if variant != 'antithetic' or self.generate != self.policy.cfg.horizon:
                raise ValueError('Caching requires full-horizon Antithetic')
            from dinowm_baseline.cached_decoder import CachedEulerDecoder
            self.cached_decoder = CachedEulerDecoder(self.policy.backbone, self.schedule, candidates)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.forecast = None
        self.errors = 0
        self.bias = self.error_square = None

    def _sample(self, context, goal, remaining, prefixes=None):
        count = self.candidates
        mirrored = self.variant in MIRRORED
        if mirrored or (self.variant == 'clean_prefix' and remaining > 1):
            count //= 2
        length = self.generate if prefixes is None else self.generate - prefixes.shape[1]
        x = self.noise * torch.randn(count, length, self.policy.cfg.action_dim,
                                     device=self.device, generator=self.generator)
        if mirrored:
            x = torch.cat((x, -x))
        deadline = torch.tensor([remaining], device=self.device)
        conditioned = self.policy.conditioned_context(context, goal[None], deadline)
        if self.cached_decoder is not None:
            return self.cached_decoder(conditioned, x)
        return self._decode(conditioned, x, prefixes)

    def _decode(self, conditioned, x, prefixes=None):
        conditioned = conditioned.expand(len(x), -1, -1)
        for start, end in self.schedule:
            step = end - start
            time = start.expand(x.shape[:2])
            if prefixes is not None:
                # Keep the executed token clean. Only the suffix receives Euler updates.
                blocks = torch.cat((prefixes, x), dim=1)
                time = torch.cat((time.new_zeros(prefixes.shape[:2]), time), dim=1)
                velocity = self.policy.backbone(conditioned, blocks, time)[:, prefixes.shape[1]:].float()
            else:
                velocity = self.policy.backbone(conditioned, x, time).float()
            if self.variant == 'midpoint':
                halfway = x + .5 * step * velocity
                middle = (start + .5 * step).expand(x.shape[:2])
                velocity = self.policy.backbone(conditioned, halfway, middle).float()
            x = x + step * velocity
        return x if prefixes is None else torch.cat((prefixes, x), dim=1)

    def _rollout(self, z, blocks, remaining):
        native = (blocks * self.action_std + self.action_mean).clamp(-1, 1)
        proposals = native.reshape(len(blocks), self.generate, 5, 25)
        prediction = self.fm.block_rollout(z.expand(len(blocks), -1), proposals[:, :remaining])
        return proposals, prediction

    def _prefix_winner(self, z, context, goal, remaining, blocks, scores):
        # The goal-policy branch executes one block. Reuse that exact prefix in
        # its original position, conditioned on the same RGB history and deadline.
        parents = scores.topk(4, largest=False).indices
        prefixes = blocks[parents, :1].repeat_interleave(self.candidates // 8, dim=0)
        completed = self._sample(context, goal, remaining, prefixes)
        _, predicted = self._rollout(z, completed, remaining)
        costs = (predicted - goal).square().sum(-1).amin(-1)
        groups = torch.cat((scores[parents, None], costs.reshape(len(parents), -1)), dim=1)
        return parents[groups.mean(dim=1).argmin()]

    def _feedback_cost(self, z, prediction, goal):
        if self.forecast is not None:
            residual = z - self.forecast
            if self.errors == 0:
                self.bias, self.error_square = residual, residual.square()
            else:
                self.bias = self.bias.lerp(residual, .15)
                self.error_square = self.error_square.lerp(residual.square(), .15)
            self.errors += 1
        error = prediction - goal
        if self.errors < 4:
            return error.square().sum(-1)

        # Cap the bias correction relative to the distance between successive references.
        horizon = torch.arange(1, prediction.shape[1] + 1, device=self.device).sqrt().clamp_max(2)
        bias = .30 * horizon[:, None] * self.bias
        previous = self.goals[self.index - 1] if self.index else self.initial
        limit = .30 * (goal - previous).norm() / bias.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        error = error + bias * limit.clamp_max(1)
        precision = (1 + self.error_square / self.error_square.mean().clamp_min(1e-6)).rsqrt()
        weights = torch.lerp(torch.ones_like(precision), precision / precision.mean(), .45)
        return (error.square() * weights).sum(-1)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Reset with the original goal frames before stepping')
        z = self.encode(np.asarray(frame)[None])[0]
        if self.observation == 0:
            self.initial = z
        self.history = (self.history + [z])[-self.policy.cfg.context:]
        padding = [self.history[0]] * (self.policy.cfg.context - len(self.history))
        context = torch.stack(padding + self.history)[None]
        self.index, remaining = planning_clock(self.observation, len(self.goals))
        goal = self.goals[self.index]
        blocks = self._sample(context, goal, remaining)
        proposals, prediction = self._rollout(z, blocks, remaining)
        if self.variant == 'antithetic_feedback':
            distance = self._feedback_cost(z, prediction, goal)
        else:
            distance = (prediction - goal).square().sum(-1)
        scores = distance.amin(-1)
        # With a single block left to score, suffixes cannot affect the decision.
        if self.variant == 'clean_prefix' and remaining > 1:
            best = self._prefix_winner(z, context, goal, remaining, blocks, scores)
        else:
            best = scores.argmin()
        if self.variant == 'antithetic_feedback':
            self.forecast = prediction[best, 0].clone()
        self.observation += 1
        return proposals[best, 0].cpu().numpy()
