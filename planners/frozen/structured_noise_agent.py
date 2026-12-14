"""Give frozen-policy proposals distinct wrist and finger noise scales."""

import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.elite_noise_agent import EliteNoisePlanningAgent


class StructuredNoisePlanningAgent(EliteNoisePlanningAgent):
    """Mix ordinary proposals with temporally coherent input-noise proposals.

    The controlled portion starts with a narrower distribution on the finger
    dimensions and more diversity on the wrist dimensions of the policy input
    noise. Optional temporal correlation spans adjacent action tokens. The same
    untouched frozen policy decodes every proposal and produces all commands.
    """

    def __init__(self, policy_path, device='cuda', structured_fraction=.5, wrist_noise=.55,
                 finger_noise=.23, temporal_correlation=.35, initial_candidates=None, **kwargs):
        if not 0 <= structured_fraction <= 1 or not 0 <= temporal_correlation < 1:
            raise ValueError('invalid structured fraction or temporal correlation')
        if not 0 <= wrist_noise <= 1 or not 0 <= finger_noise <= 1:
            raise ValueError('noise scales must be in [0, 1]')
        if initial_candidates is None:
            initial_candidates = kwargs.get('candidates', 32)
        super().__init__(policy_path, device, initial_candidates=initial_candidates, **kwargs)
        if self.initial_candidates != self.candidates:
            raise ValueError('structured noise compares proposals in one batch')
        if self.policy.cfg.action_dim != STRIDE * RAW_ACTION_DIM:
            raise ValueError('policy must use the released block representation')
        self.structured_fraction = structured_fraction
        scale = torch.full((RAW_ACTION_DIM,), finger_noise, device=device)
        scale[:3] = wrist_noise
        self._structured_scale = scale.repeat(STRIDE)
        offsets = torch.arange(self.generate, device=device)
        covariance = temporal_correlation ** (offsets[:, None] - offsets).abs().float()
        self._noise_factor = torch.linalg.cholesky(covariance)

    def _noise(self, count):
        count_structured = round(count * self.structured_fraction)
        if not count_structured:
            return super()._noise(count)
        standard = torch.randn(count, self.generate, self.policy.cfg.action_dim,
                               device=self.device, generator=self.generator)
        separate = count - count_structured
        ordinary = standard[:separate] * self.temperature
        structured = (self._noise_factor @ standard[separate:]) * self._structured_scale
        return torch.cat((ordinary, structured))
