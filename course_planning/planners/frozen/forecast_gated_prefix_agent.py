"""Allocate conditional completions using errors from executed prefixes."""

from collections import deque

import torch

from planners.frozen.clean_prefix_agent import CleanPrefixPlanningAgent
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ForecastGatedPrefixPlanningAgent(TimedGoalPlanningAgent):
    """Test suffixes only when their two-block prefixes appear distinguishable."""

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 temperature=.35, execute=2, policy_amp=True, **kwargs):
        if candidates != 32 or initial_candidates not in (None, 32):
            raise ValueError('forecast-gated completion requires a 32-trajectory budget')
        if execute != 2:
            raise ValueError('forecast-gated completion uses two executed blocks')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         temperature=temperature, execute=execute, policy_amp=policy_amp, **kwargs)
        if self.generate <= execute or self.consensus_top != 1:
            raise ValueError('forecast-gated completion requires a suffix and one selected prefix')
        self.prefix_blocks = execute
        self._completion_schedule = tuple(
            (torch.cat((torch.zeros_like(time[:execute]), time[execute:])), delta[execute:])
            for time, delta in self._sampler_schedule if bool(delta[execute:].any())
        )
        self._spread_quantiles = torch.tensor((.25, .75), device=self.device, dtype=torch.float32)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._prefix_errors = deque(maxlen=4)
        self._pending_forecast = None
        self._endpoints = None
        self._last_spread = None
        self._parent_indices = None
        self._group_costs = None
        self.last_candidate_evaluations = 0
        self.last_completion_count = 0
        self.allocation_counts = dict(cold_or_untrusted=0, warm_independent=0, conditional_completion=0)

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        if current != previous:
            self._prefix_errors.clear()
            self._pending_forecast = None
            self._last_spread = None
        elif self._pending_forecast is not None:
            ending, forecast = self._pending_forecast
            if len(self.executed) >= ending:
                if len(self.executed) == ending:
                    error = (latent - forecast).norm()
                    if bool(error.isfinite()):
                        self._prefix_errors.append(error)
                self._pending_forecast = None
        return current

    def _path_cost(self, prediction, goal):
        self._endpoints = prediction[:, self.execute - 1].float().clone()
        return super()._path_cost(prediction, goal)

    def _search(self, context, goal, history, past):
        self._parent_indices = None
        self._group_costs = None
        self.last_completion_count = 0
        radius = None
        if self._last_spread is not None and len(self._prefix_errors) == self._prefix_errors.maxlen:
            floor = .05 * self.gap[self.index].clamp_min(1e-8).sqrt()
            radius = torch.maximum(torch.stack(tuple(self._prefix_errors)).quantile(.5), floor)
        reserve = 8 if radius is not None and bool(self._last_spread > 2 * radius) else 0
        ordinary = self._decode(self._noise(self.candidates - reserve), context)
        costs = self._score(ordinary, goal, history, past)
        endpoints = self._endpoints
        distances = (endpoints - goal).norm(dim=-1)
        lower, upper = torch.quantile(distances, self._spread_quantiles)
        self._last_spread = upper - lower
        self.last_candidate_evaluations = len(ordinary)
        if not reserve:
            self.allocation_counts['cold_or_untrusted'] += 1
            return ordinary, costs

        if bool(self._last_spread > 2 * radius):
            elite = costs.topk(6, largest=False, sorted=True).indices
            elite = elite[distances[elite] <= distances.median()]
            pairs = (torch.cdist(endpoints[elite], endpoints[elite]) > 2 * radius).triu(1).nonzero()
            if len(pairs):
                self._parent_indices = elite[pairs[0]]
        if self._parent_indices is None:
            extra = self._decode(self._noise(reserve), context)
        else:
            prefixes = ordinary[self._parent_indices, :self.execute].repeat_interleave(reserve // 2, dim=0)
            extra = CleanPrefixPlanningAgent._complete(self, prefixes, context)
            self.last_completion_count = len(extra)

        extra_costs = self._score(extra, goal, history, past)
        self._endpoints = torch.cat((endpoints, self._endpoints), dim=0)
        self.last_candidate_evaluations += len(extra)
        if self._parent_indices is not None:
            groups = torch.cat((costs[self._parent_indices, None], extra_costs.reshape(2, -1)), dim=1)
            self._group_costs = groups.mean(dim=1)
            self.allocation_counts['conditional_completion'] += 1
        else:
            self.allocation_counts['warm_independent'] += 1
        return torch.cat((ordinary, extra), dim=0), torch.cat((costs, extra_costs))

    def _select_candidate(self, blocks, costs):
        if self._parent_indices is None:
            best = super()._select_candidate(blocks, costs)
        else:
            best = CleanPrefixPlanningAgent._select_candidate(self, blocks, costs)
        self._pending_forecast = (len(self.executed) + self.execute, self._endpoints[best].clone())
        return best
