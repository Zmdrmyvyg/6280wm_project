"""Policy sampling with optional BF16 autocast and frozen weights."""

import torch

from .continuation import ContinuationPlanningAgent


class PrecisionContinuationPlanningAgent(ContinuationPlanningAgent):
    """Choose FP32 or native CUDA BF16 arithmetic for policy sampling only.

    CPU always uses FP32, recorded by ``effective_sample_precision``. CUDA BF16
    requests fail if native support is unavailable; they never become FP16.
    The inherited sampler owns noise, Euler updates, and returned action dtype.
    In the released FP32-default policy, its explicit velocity ``.float()``
    keeps integration and sampled blocks FP32 under BF16 forward autocast.
    """

    def __init__(self, policy_path, device='cuda', *, sample_precision='fp32', **kwargs):
        if sample_precision not in ('bf16', 'fp32'):
            raise ValueError('sample_precision must be bf16 or fp32')
        sampling_device = torch.device(device)
        if sampling_device.type not in ('cpu', 'cuda'):
            raise ValueError('precision continuation supports only cpu or cuda')
        if sample_precision == 'bf16' and sampling_device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA BF16 sampling requested but CUDA is unavailable')
            with torch.cuda.device(sampling_device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise RuntimeError('CUDA BF16 sampling requires native BF16 support')
        self.sample_precision = sample_precision
        self.effective_sample_precision = (
            sample_precision if sampling_device.type == 'cuda' else 'fp32'
        )
        super().__init__(policy_path, device, **kwargs)

    def _sample_candidates(self, policy_context):
        # One context covers the entire unchanged sample call. Explicitly disable
        # ambient autocast for the FP32 control and the documented CPU fallback.
        with torch.autocast(
            device_type=self._device_type,
            dtype=torch.bfloat16,
            enabled=self.effective_sample_precision == 'bf16',
            cache_enabled=True,
        ):
            return super()._sample_candidates(policy_context)

    def episode_diagnostics(self):
        return dict(super().episode_diagnostics(),
                    requested_sample_precision=self.sample_precision,
                    effective_sample_precision=self.effective_sample_precision)
