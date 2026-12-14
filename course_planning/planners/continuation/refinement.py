"""One bounded local search round around the best policy proposals."""

import torch

from .trajectory import TrajectoryPlanningAgent
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE


class RefinementPlanningAgent(TrajectoryPlanningAgent):
    """Perturb early actions of elite chunks and retain the original proposals."""

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, *,
                 refinement_candidates=8, elite_count=2, noise_std=.10, refine_blocks=4,
                 seed=0, **kwargs):
        if not isinstance(refinement_candidates, int) or not 2 <= refinement_candidates <= 16:
            raise ValueError('refinement_candidates must be between 2 and 16')
        if not isinstance(candidates, int) or candidates < 2:
            raise ValueError('refinement requires at least 2 fresh candidates')
        if not isinstance(elite_count, int) or not 1 <= elite_count <= min(candidates, refinement_candidates):
            raise ValueError('elite_count must be between 1 and both candidate counts')
        if not 0 < noise_std <= .25:
            raise ValueError('noise_std must be positive and at most 0.25')
        if not isinstance(refine_blocks, int) or refine_blocks < 1:
            raise ValueError('refine_blocks must be a positive integer')

        self._refinement_generator = torch.Generator(device)
        self._seed_refinement(seed)
        super().__init__(policy_path, device, candidates, tau, seed=seed, **kwargs)
        self.refinement_candidates = refinement_candidates
        self.elite_count = elite_count
        self.refine_blocks = min(refine_blocks, self.generate)
        controls = self.refine_blocks * STRIDE
        taper = torch.arange(controls, 0, -1, dtype=torch.float32, device=device) / controls
        self._noise_scale = (noise_std * taper).reshape(1, self.refine_blocks, STRIDE, 1)

    def _seed_refinement(self, seed):
        # Keep the perturbation stream separate from the policy's proposal stream.
        self._refinement_generator.manual_seed((int(seed) % (1 << 64)) ^ 0x9E3779B97F4A7C15)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        if seed is not None:
            self._seed_refinement(seed)
        self.refinement_rounds = 0
        self.refinement_selected = 0

    def _plan(self, policy_context):
        fresh = self._sample_candidates(policy_context)
        best_fresh = self._best_candidate(fresh)
        fresh_cost = self.last_distance
        elite = fresh_cost.argsort(stable=True)[:self.elite_count]
        repeats = (self.refinement_candidates + self.elite_count - 1) // self.elite_count
        parents = elite.repeat(repeats)[:self.refinement_candidates]

        refined = fresh[parents].reshape(self.refinement_candidates, self.generate, STRIDE, RAW_ACTION_DIM)
        noise = torch.randn(
            (self.refinement_candidates, 1, 1, RAW_ACTION_DIM),
            device=fresh.device, dtype=fresh.dtype, generator=self._refinement_generator,
        ).clamp_(-2, 2)
        # A single correlated offset per actuator tapers to zero over the early controls.
        refined[:, :self.refine_blocks] += noise * self._noise_scale
        refined = refined.flatten(2)
        best_refined = self._best_candidate(refined)
        refined_cost = self.last_distance
        self.last_distance = torch.cat([fresh_cost, refined_cost])
        self.refinement_rounds += 1
        if refined_cost[best_refined] < fresh_cost[best_fresh]:
            self.refinement_selected += 1
            return refined[best_refined]
        return fresh[best_fresh]

    def episode_diagnostics(self):
        return {
            'refinement_rounds': self.refinement_rounds,
            'refinement_selected': self.refinement_selected,
        }
