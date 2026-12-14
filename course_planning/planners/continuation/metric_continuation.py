"""Combine retained action plans with bounded variance-normalized ranking."""

from .continuation import ContinuationPlanningAgent
from .metric import MetricPlanningAgent


class MetricContinuationPlanningAgent(ContinuationPlanningAgent, MetricPlanningAgent):
    """Rescore fresh proposals and the shifted winner with the same latent metric.

    Both parent classes use cooperative initialization: continuation supplies the
    proposal retention, and metric supplies terminal scoring. Goal advancement,
    policy sampling, and model parameters retain their original behavior.
    """

    def __init__(self, policy_path, device='cuda', *, max_reuse=15, weight_power=1., **kwargs):
        super().__init__(policy_path, device, max_reuse=max_reuse,
                         weight_power=weight_power, **kwargs)
