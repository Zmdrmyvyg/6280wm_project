"""Opt-in CUDA graph replay for the fixed-shape parts of staged planning."""

import torch

from assignment.training.data.cache import BLOCK_ACTION_DIM
from planners.frozen.midpoint_policy_agent import MidpointPolicyPlanningAgent
from planners.frozen.midpoint_to_timed_agent import MidpointToTimedPlanningAgent
from planners.frozen.staged_feedback_agent import StagedFeedbackPlanningAgent
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class _FixedForecastGraph:
    """Capture a decoder and raw forecast with synthetic full-history inputs."""

    def __init__(self, agent, decode, stream):
        device = agent.device
        latent = agent.policy.cfg.latent_dim
        shapes = ((32, 16, BLOCK_ACTION_DIM), (1, latent), (3, latent), (2, BLOCK_ACTION_DIM))
        self.inputs = tuple(torch.zeros(shape, device=device, dtype=torch.float32) for shape in shapes)

        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(2):
                self._forward(agent, decode)
        current.wait_stream(stream)

        # Each solver gets its own pool. Episodes can switch between these
        # graphs in either order across resets.
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream), torch.no_grad():
            self.blocks, self.prediction = self._forward(agent, decode)

    def _forward(self, agent, decode):
        noise, context, history, past = self.inputs
        blocks = decode(agent, noise, context)
        # Match the ordinary scorer's clipped, renormalized policy controls.
        clipped = (blocks * agent._action_std + agent._action_mean).clamp(-1., 1.)
        normalized = (clipped - agent._action_mean) / agent._action_std
        actions = torch.cat((past[None].expand(32, -1, -1), normalized), dim=1)
        with agent._autocast():
            prediction = agent.encoder.rollout(history[None].expand(32, -1, -1),
                                               agent.encoder.action_encoder(actions), 16)
        return blocks, prediction

    def accepts(self, context, history, past):
        return past is not None and all(
            value.shape == target.shape and value.dtype == target.dtype and value.device == target.device
            and value.is_contiguous()
            for value, target in zip((context, history, past), self.inputs[1:], strict=True)
        )

    def replay(self, noise, context, history, past):
        for target, value in zip(self.inputs, (noise, context, history, past), strict=True):
            target.copy_(value)
        self.graph.replay()
        return self.blocks, self.prediction


class _PhaseGraphMixin:
    """Keep goal timing, random sampling, and ranking on the ordinary path."""

    def __init__(self, policy_path, device='cuda', cuda_graph=True, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self._forecast_graphs = {}
        if (cuda_graph and self._device_type == 'cuda' and self.policy_amp
                and self.candidates == self.initial_candidates == 32
                and self.generate == 16 and self.n_steps == 10 and self.lag == 0
                and self.policy.cfg.context == 1 and self.encoder.cfg.context == 3
                and self.policy.cfg.latent_dim == self.encoder.cfg.dim
                and self.policy.cfg.action_dim == BLOCK_ACTION_DIM
                and torch.get_default_dtype() == torch.float32):
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream(device=self.device)
                self._forecast_graphs = {
                    False: _FixedForecastGraph(self, MidpointPolicyPlanningAgent._decode, stream),
                    True: _FixedForecastGraph(self, TimedGoalPlanningAgent._decode, stream),
                }

    def _search(self, context, goal, history, past):
        graph = self._forecast_graphs.get(self._use_timed)
        if graph is None or not graph.accepts(context, history, past):
            return super()._search(context, goal, history, past)
        noise = self._noise(self.initial_candidates)
        blocks, prediction = graph.replay(noise, context, history, past)
        # The live goal and residual state are used here. The inherited
        # selector consumes the prediction and clones any queued forecasts
        # before these output buffers can be overwritten by another replay.
        return blocks, self._path_cost(prediction, goal)


class GraphMidpointToTimedPlanningAgent(_PhaseGraphMixin, MidpointToTimedPlanningAgent):
    """Midpoint-to-Euler planning with constructor-captured CUDA graphs."""


class GraphStagedFeedbackPlanningAgent(_PhaseGraphMixin, StagedFeedbackPlanningAgent):
    """Staged mirrored feedback planning with constructor-captured CUDA graphs."""
