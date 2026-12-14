"""Refine a frozen policy's initial noise using frozen world-model gradients."""

from contextlib import nullcontext

import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class GradientNoisePlanningAgent(TimedGoalPlanningAgent):
    """Take one bounded step in a smooth subspace of the policy's initial noise.

    A guided decision with the default budget uses 24 fresh full trajectories,
    four differentiable prefix rerolls of selected fresh trajectories, and four
    fresh full decodes after refinement. The prefix rerolls count against the
    32-evaluation cap. Only full decodes compete for execution.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, gradient_candidates=4,
                 gradient_horizon=8, gradient_rms=.06, gradient_every=2,
                 temperature=.35, execute=2, policy_amp=True, **kwargs):
        if not isinstance(candidates, int) or not 1 <= candidates <= 32:
            raise ValueError('candidates must be an integer from 1 to 32')
        if (not isinstance(gradient_candidates, int)
                or not 0 <= gradient_candidates <= candidates // 3):
            raise ValueError('each gradient candidate requires one anchor and two evaluation slots')
        if not isinstance(gradient_horizon, int) or gradient_horizon < 1:
            raise ValueError('gradient_horizon must be a positive integer')
        if not 0. < gradient_rms <= 1.:
            raise ValueError('gradient_rms must be greater than zero and at most one')
        if not isinstance(gradient_every, int) or gradient_every < 1:
            raise ValueError('gradient_every must be a positive integer')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         temperature=temperature, execute=execute, policy_amp=policy_amp, **kwargs)
        self.gradient_candidates = gradient_candidates
        self.gradient_horizon = min(gradient_horizon, self.generate)
        if gradient_candidates and self.gradient_horizon < max(execute, self.path_window):
            raise ValueError('gradient_horizon must include the executed blocks and path window')
        if self.consensus_top > candidates - gradient_candidates:
            raise ValueError('consensus_top exceeds the complete candidates in a guided decision')
        self.gradient_rms = gradient_rms
        self.gradient_every = gradient_every
        if self.policy.cfg.action_dim != STRIDE * RAW_ACTION_DIM:
            raise ValueError('policy must use the released block representation')

        # Two temporal modes per input channel, shared across a block's controls.
        time = torch.linspace(-1., 1., self.gradient_horizon, device=self.device)
        time = time - time.mean()
        self._noise_basis = torch.stack((torch.ones_like(time), time), dim=1)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._replans = 0
        self.last_candidate_evaluations = 0

    def _expand_noise_offset(self, coefficients):
        by_block = self._noise_basis @ coefficients
        return by_block.repeat(1, 1, STRIDE)

    def _decode_prefix(self, blocks, context):
        count, length = blocks.shape[:2]
        context = context[None].expand(count, -1, -1)
        updates = self.n_steps + (length - 1) * min(self.n_steps, self.lag)
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule[:updates]:
                velocity = self.policy(context, blocks, time[:length].expand(count, -1)).float()
                blocks = blocks + delta[None, :length, None] * velocity
        return blocks

    def _differentiable_cost(self, blocks, goal, history, past):
        count, length = blocks.shape[:2]
        raw = (blocks * self._action_std + self._action_mean).clamp(-1., 1.)
        controls = (raw - self._action_mean) / self._action_std
        if past is not None:
            controls = torch.cat((past[None].expand(count, -1, -1), controls), dim=1)
        latents = history[None].expand(count, -1, -1)
        initial_frames = latents.shape[1]
        with self._autocast():
            actions = self.encoder.action_encoder(controls)
            # The released rollout disables gradients. Mirror its recurrence
            # locally to differentiate only with respect to the noise input.
            for _ in range(length):
                window = latents[:, -self.encoder.cfg.context:]
                first = latents.shape[1] - window.shape[1]
                predicted = self.encoder.predict(window, actions[:, first:first + window.shape[1]])
                latents = torch.cat((latents, predicted[:, -1:]), dim=1)
        return self._path_cost(latents[:, initial_frames:], goal)

    def _refine(self, anchors, context, goal, history, past):
        length = self.gradient_horizon
        start = anchors[:, :length]
        with torch.enable_grad():
            coefficients = torch.zeros(len(anchors), 2, RAW_ACTION_DIM, device=self.device,
                                       requires_grad=True)
            altered = start + self._expand_noise_offset(coefficients)
            paths = self._decode_prefix(altered, context)
            costs = self._differentiable_cost(paths, goal, history, past)
            # A fixed loss scale preserves small gradients in float16 kernels.
            # Request only noise gradients and leave the model parameters untouched.
            gradients, = torch.autograd.grad(32. * costs.sum(), coefficients)
        finite = gradients.isfinite().all(dim=(1, 2), keepdim=True)
        direction = self._expand_noise_offset(torch.where(finite, gradients, 0.))
        rms = direction.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
        refined_prefix = start - self.gradient_rms * direction / rms
        return torch.cat((refined_prefix, anchors[:, length:]), dim=1)

    def _search(self, context, goal, history, past):
        guided = self._replans % self.gradient_every == 0
        self._replans += 1
        count = self.gradient_candidates if guided else 0
        noise = self._noise(self.candidates - 2 * count)
        fresh = self._decode(noise, context)
        costs = self._score(fresh, goal, history, past)
        self.last_candidate_evaluations = len(fresh)
        if not count:
            return fresh, costs

        anchors = noise[costs.topk(count, largest=False).indices]
        refined_noise = self._refine(anchors, context, goal, history, past)
        refined = self._decode(refined_noise, context)
        refined_costs = self._score(refined, goal, history, past)
        self.last_candidate_evaluations += count + len(refined)
        return torch.cat((fresh, refined), dim=0), torch.cat((costs, refined_costs), dim=0)
