"""Sample policy trajectories with shorter midpoint intervals at high noise."""

from contextlib import nullcontext

import torch

from planners.frozen.midpoint_policy_agent import MidpointPolicyPlanningAgent


class WarpedMidpointPlanningAgent(MidpointPolicyPlanningAgent):
    """Change the integration grid while preserving the full planning horizon."""

    def __init__(self, policy_path, device='cuda', n_steps=10, early_refinement=True, **kwargs):
        if not isinstance(early_refinement, bool):
            raise ValueError('early_refinement must be a boolean')
        if early_refinement and n_steps != 10:
            raise ValueError('early refinement requires ten policy evaluations')
        super().__init__(policy_path, device, n_steps=n_steps, **kwargs)
        self.early_refinement = early_refinement
        if early_refinement:
            edges = 1. - torch.tensor((0., .12, .28, .48, .72, 1.), device=self.device, dtype=torch.float32)
            starts = edges[:-1]
            deltas = edges[1:] - starts
            middles = starts + .5 * deltas
            self._warped_schedule = tuple(zip(starts.unbind(), middles.unbind(), deltas.unbind()))

    def _decode(self, noise, context):
        if not self.early_refinement:
            return super()._decode(noise, context)
        batch_size = len(noise)
        context = context[None].expand(batch_size, -1, -1)
        actions = noise
        with self._autocast() if self.policy_amp else nullcontext():
            for start, middle, delta in self._warped_schedule:
                slope = self.policy(context, actions, start.expand(batch_size, self.generate)).float()
                midpoint = actions + .5 * delta * slope
                slope = self.policy(context, midpoint, middle.expand(batch_size, self.generate)).float()
                actions = actions + delta * slope
        return actions
