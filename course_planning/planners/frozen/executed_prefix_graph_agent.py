"""Optional fixed-shape CUDA replay for the existing executed-history search."""

import torch

from planners.frozen.executed_prefix_context_agent import ExecutedPrefixContextPlanningAgent
from planners.frozen.phase_graph_agent import _FixedForecastGraph


class _ExecutedPrefixForecastGraph(_FixedForecastGraph):
    """Retain the native 14-block forecast for warm searches."""

    def _forward(self, agent, decode):
        noise, context, history, past = self.inputs
        blocks = decode(agent, noise, context, history, past)
        count, horizon = blocks.shape[:2]
        clipped = (blocks * agent._action_std + agent._action_mean).clamp(-1., 1.)
        normalized = (clipped - agent._action_mean) / agent._action_std
        actions = torch.cat((past[None].expand(count, -1, -1), normalized), dim=1)
        with agent._autocast():
            prediction = agent.encoder.rollout(history[None].expand(count, -1, -1),
                                               agent.encoder.action_encoder(actions), horizon)
        return blocks, prediction


def _decode_warm(agent, noise, context, history, past):
    if agent.history_candidates:
        return agent._decode_with_history(noise, context, history[-3], past[-2:])
    return agent._decode(noise, context)[:, :-2]


class GraphExecutedPrefixContextPlanningAgent(ExecutedPrefixContextPlanningAgent):
    """Replay the warm decoder and forecast with goal timing and sampling unchanged."""

    def __init__(self, policy_path, device='cuda', *, cuda_graph=False, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self._forecast_graph = None
        if (cuda_graph and self._device_type == 'cuda' and self.policy_amp and self.encoder.cfg.context == 3
                and self.policy.cfg.latent_dim == self.encoder.cfg.dim and torch.get_default_dtype() == torch.float32):
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream(device=self.device)
                self._forecast_graph = _ExecutedPrefixForecastGraph(self, _decode_warm, stream)

    def _search(self, context, goal, history, past):
        graph = self._forecast_graph
        if (graph is None or self._goal_age < 3 or torch.get_default_dtype() != torch.float32
                or not graph.accepts(context, history, past)):
            return super()._search(context, goal, history, past)

        # Keep random sampling outside the graph in the native order. The
        # inherited selector consumes the replay buffers before the next search.
        noise = self._noise(self.candidates)
        blocks, prediction = graph.replay(noise, context, history, past)
        return blocks, self._path_cost(prediction, goal)
