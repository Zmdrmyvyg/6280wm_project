"""Use the frozen policy's denoising trace as a bounded ranking signal."""

from contextlib import nullcontext

import torch

from planners.frozen.antithetic_policy_agent import AntitheticPolicyPlanningAgent


class FlowEffortPlanningAgent(AntitheticPolicyPlanningAgent):
    """Penalize excess denoising effort only on the executable policy prefix.

    World-Coherent Decoding §3.2 uses the kinetic cost of the action flow.
    Here we subtract the straight-line cost to isolate deviation from a direct
    flow path. The Euler updates and full frozen world-model rollout remain
    unchanged. Large physical actions can still have low excess flow effort.
    """

    def __init__(self, policy_path, device='cuda', effort_weight=.12, lag=0,
                 temperature=.35, execute=2, policy_amp=True, **kwargs):
        if not 0. <= effort_weight <= .5:
            raise ValueError('effort_weight must be between zero and .5')
        if effort_weight and lag != 0:
            raise ValueError('active flow-effort scoring requires lag=0')
        super().__init__(policy_path, device, lag=lag, temperature=temperature,
                         execute=execute, policy_amp=policy_amp, **kwargs)
        self.effort_weight = effort_weight
        if effort_weight:
            # At lag zero, all tokens share each Euler time increment.
            self._step_widths = tuple(delta[0].abs() for _, delta in self._sampler_schedule)
            self._duration = torch.stack(self._step_widths).sum()

    def _decode(self, noise, context):
        if not self.effort_weight:
            return super()._decode(noise, context)

        count = len(noise)
        context = context[None].expand(count, -1, -1)
        blocks = noise
        energy = noise.new_zeros(count)
        with self._autocast() if self.policy_amp else nullcontext():
            for (time, delta), width in zip(self._sampler_schedule, self._step_widths):
                velocity = self.policy(context, blocks, time.expand(count, -1)).float()
                blocks = blocks + delta[None, :, None] * velocity
                energy = energy + width * velocity[:, :self.execute].square().mean(dim=(1, 2))
        displacement = blocks[:, :self.execute] - noise[:, :self.execute]
        chord_energy = displacement.square().mean(dim=(1, 2)) / self._duration
        self._prefix_effort = (energy - chord_energy).clamp_min(0.)
        return blocks

    def _apply_effort_penalty(self, goal_costs, effort):
        quartiles = torch.quantile(torch.stack((goal_costs, effort)),
                                   goal_costs.new_tensor((.25, .50, .75)), dim=1)
        goal_spread, effort_spread = quartiles[2] - quartiles[0]
        excess = (effort - quartiles[1, 1] - 1e-6).clamp_min(0.)
        severity = (excess / effort_spread.clamp_min(1e-6)).clamp_max(1.)
        penalized = goal_costs + self.effort_weight * goal_spread * severity
        finite = goal_costs.isfinite().all() & effort.isfinite().all()
        return torch.where(finite, penalized, goal_costs)

    def _search(self, context, goal, history, past):
        blocks, costs = super()._search(context, goal, history, past)
        if self.effort_weight:
            costs = self._apply_effort_penalty(costs, self._prefix_effort)
        return blocks, costs
