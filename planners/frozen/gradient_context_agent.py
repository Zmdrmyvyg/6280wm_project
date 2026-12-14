"""Steer a small fraction of frozen-policy proposals in observation latent space."""

from contextlib import nullcontext

import torch

from planners.frozen.gradient_noise_agent import GradientNoisePlanningAgent


class GradientContextPlanningAgent(GradientNoisePlanningAgent):
    """Refine the policy conditioning input and decode its complete action plan.

    Take one small gradient step on the normalized policy context of some
    selected proposals. Rollouts for scoring and their gradients always start
    from the real world-model history. Complete frozen-policy decodes alone
    compete for execution. Every prefix reroll counts against the same budget.
    """

    def __init__(self, policy_path, device='cuda', context_rms=.06, **kwargs):
        if not 0 < context_rms <= 1:
            raise ValueError('context RMS must be in (0,1]')
        super().__init__(policy_path, device, **kwargs)
        self.context_rms = context_rms

    def _decode_contexts(self, noise, contexts):
        count, length = noise.shape[:2]
        updates = self.n_steps + (length - 1) * min(self.n_steps, self.lag)
        blocks = noise
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule[:updates]:
                velocity = self.policy(contexts, blocks, time[:length].expand(count, -1)).float()
                blocks = blocks + delta[None, :length, None] * velocity
        return blocks

    def _refine_context(self, anchors, context, goal, history, past):
        with torch.enable_grad():
            adjusted = context[None].expand(len(anchors), -1, -1).clone().requires_grad_(True)
            actions = self._decode_contexts(anchors[:, :self.gradient_horizon], adjusted)
            costs = self._differentiable_cost(actions, goal, history, past)
            direction, = torch.autograd.grad(32. * costs.sum(), adjusted)
        valid = direction.isfinite().all(dim=(-1, -2), keepdim=True)
        direction = torch.where(valid, direction, 0.)
        rms = direction.square().mean(dim=(-1, -2), keepdim=True).sqrt().clamp_min(1e-12)
        return context[None] - self.context_rms * direction / rms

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
        contexts = self._refine_context(anchors, context, goal, history, past)
        refined = self._decode_contexts(anchors, contexts)
        refined_costs = self._score(refined, goal, history, past)
        self.last_candidate_evaluations += count + len(refined)
        return torch.cat((fresh, refined)), torch.cat((costs, refined_costs))
