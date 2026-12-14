"""Sample extra recovery proposals from nearby released subgoal observations."""

import torch

from planners.frozen.path_cost_agent import PathCostPlanningAgent


class ReferenceProposalPlanningAgent(PathCostPlanningAgent):
    """Reserve part of the proposal budget for reference-guided sampling when stalled.

    The policy samples most proposals from the real observation context. After
    the observed distance to the active goal stops improving, a small branch
    instead samples from a context whose last latent is interpolated toward a
    nearby released subgoal. The world model evaluates both branches from the
    same real observation and action history, against the original active goal.
    """

    def __init__(self, policy_path, device='cuda', candidates=16,
                 reference_candidates=4, stall_blocks=24, min_progress=.05,
                 reference_weight=.5, **kwargs):
        if not isinstance(candidates, int) or not 2 <= candidates <= 32:
            raise ValueError('candidates must be between 2 and 32 for world-model ranking')
        if (not isinstance(reference_candidates, int) or
                not 0 <= reference_candidates < candidates):
            raise ValueError('reference_candidates must leave at least one real-context candidate')
        if not isinstance(stall_blocks, int) or stall_blocks < 1:
            raise ValueError('stall_blocks must be a positive integer')
        if not 0. <= min_progress <= 1.:
            raise ValueError('min_progress must be between 0 and 1')
        if not 0. < reference_weight <= 1.:
            raise ValueError('reference_weight must be greater than 0 and at most 1')
        self.reference_candidates = reference_candidates
        self.stall_blocks = stall_blocks
        self.min_progress = min_progress
        self.reference_weight = reference_weight
        super().__init__(policy_path, device, candidates=candidates, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._best_observed_distance = None
        self._blocks_without_progress = 0

    def goal_index(self, latent):
        previous = self.index
        active = super().goal_index(latent)
        if self.reference_candidates == 0:
            return active

        distance = (latent - self.goals[active]).square().sum()
        if (active != previous or self._best_observed_distance is None or
                distance < self._best_observed_distance - self.min_progress * self.gap[active]):
            self._best_observed_distance = distance
            self._blocks_without_progress = 0
        else:
            self._blocks_without_progress += 1
        return active

    def _propose(self, context):
        if self.reference_candidates == 0 or self._blocks_without_progress < self.stall_blocks:
            return super()._propose(context)

        # Find the closest reference within one subgoal of the active goal.
        references = self.goals[max(0, self.index - 1):self.index + 2]
        latent = self.frames[-1]
        distances = (references - latent).square().sum(-1)
        local_index = distances.argmin().reshape(1)
        reference = references.index_select(0, local_index)[0]
        reference_normalized = (reference - self.z_mean) / self.z_std

        # Modify the context of the reserved policy proposals only. The parent
        # step still rolls every candidate forward from the actual observations.
        proposal_context = context.clone()
        last_latents = proposal_context[-self.reference_candidates:, -1, :]
        last_latents.copy_(torch.lerp(last_latents, reference_normalized, self.reference_weight))
        return super()._propose(proposal_context)
