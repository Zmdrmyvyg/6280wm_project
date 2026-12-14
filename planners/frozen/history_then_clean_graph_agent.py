"""Replay the warm history opening of the released-model composite planner."""

import torch

from planners.frozen.executed_prefix_context_agent import ExecutedPrefixContextPlanningAgent
from planners.frozen.executed_prefix_graph_agent import _ExecutedPrefixForecastGraph
from planners.frozen.history_then_clean_prefix_agent import HistoryThenCleanPrefixPlanningAgent


def _decode_opening(agent, noise, context, history, past):
    return ExecutedPrefixContextPlanningAgent._decode_with_history(agent, noise, context, history[-3], past[-2:])


class GraphHistoryThenCleanPrefixPlanningAgent(HistoryThenCleanPrefixPlanningAgent):
    """Leave the reference switch and both CleanPrefix batches on the native path."""

    def __init__(self, policy_path, device='cuda', *, cuda_graph=False, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self._forecast_graph = None
        if (cuda_graph and self._device_type == 'cuda' and self.policy_amp and self.encoder.cfg.context == 3
                and self.policy.cfg.latent_dim == self.encoder.cfg.dim and torch.get_default_dtype() == torch.float32):
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream(device=self.device)
                self._forecast_graph = _ExecutedPrefixForecastGraph(self, _decode_opening, stream)

    def _search(self, context, goal, history, past):
        graph = self._forecast_graph
        if (self._confirmed_switch or graph is None or self._goal_age < 3
                or torch.get_default_dtype() != torch.float32 or not graph.accepts(context, history, past)):
            return super()._search(context, goal, history, past)

        noise = self._noise(self.candidates)
        blocks, prediction = graph.replay(noise, context, history, past)
        self.last_candidate_evaluations = len(blocks)
        return blocks, self._path_cost(prediction, goal)
