"""Opt-in fixed CUDA graph replay for eager single-solver planners."""

import torch

from assignment.training.data.cache import BLOCK_ACTION_DIM
from planners.frozen.checkpoint_metric_agent import CheckpointMetricTimedPlanningAgent
from planners.frozen.late_suffix_mirroring_agent import LateSuffixMirroringPlanningAgent
from planners.frozen.midpoint_policy_agent import MidpointPolicyPlanningAgent
from planners.frozen.phase_graph_agent import _FixedForecastGraph
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class _SingleSolverGraphMixin:
    """Replay a solver and its raw forecast while keeping live decisions eager."""

    _graph_decoder = staticmethod(TimedGoalPlanningAgent._decode)

    def __init__(self, policy_path, device='cuda', *, cuda_graph=False, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self._forecast_graph = None
        if (cuda_graph and self._device_type == 'cuda' and self.policy_amp
                and self.candidates == self.initial_candidates == 32
                and self.generate == 16 and self.n_steps == 10 and self.lag == 0
                and self.policy.cfg.context == 1 and self.encoder.cfg.context == 3
                and self.policy.cfg.latent_dim == self.encoder.cfg.dim
                and self.policy.cfg.action_dim == BLOCK_ACTION_DIM
                and torch.get_default_dtype() == torch.float32
                and type(self)._decode is self._graph_decoder):
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream(device=self.device)
                self._forecast_graph = _FixedForecastGraph(self, self._graph_decoder, stream)

    def _search(self, context, goal, history, past):
        graph = self._forecast_graph
        if (graph is None or torch.get_default_dtype() != torch.float32
                or not graph.accepts(context, history, past)):
            return super()._search(context, goal, history, past)

        noise = self._noise(self.initial_candidates)
        blocks, prediction = graph.replay(noise, context, history, past)
        # The native selector and queue consume these borrowed graph buffers
        # before the next search. The goal and scoring remain on the live path.
        return blocks, self._path_cost(prediction, goal)


class GraphMidpointPolicyPlanningAgent(_SingleSolverGraphMixin, MidpointPolicyPlanningAgent):
    """Optionally replay the existing midpoint decoder and forecast."""

    _graph_decoder = staticmethod(MidpointPolicyPlanningAgent._decode)


class GraphTimedGoalPlanningAgent(_SingleSolverGraphMixin, TimedGoalPlanningAgent):
    """Optionally replay the existing timed Euler decoder and forecast."""


class GraphLateSuffixMirroringPlanningAgent(_SingleSolverGraphMixin, LateSuffixMirroringPlanningAgent):
    """Replay Euler and forecast with the live suffix-mirroring noise."""


class GraphCheckpointMetricTimedPlanningAgent(_SingleSolverGraphMixin, CheckpointMetricTimedPlanningAgent):
    """Replay Euler and forecast before applying the live checkpoint metric."""
