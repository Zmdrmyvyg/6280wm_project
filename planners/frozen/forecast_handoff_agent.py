"""Prefer a fresh continuation of the last plan when its forecast was reliable."""

from typing import NamedTuple

import torch

from assignment.training.data.cache import STRIDE
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class _Handoff(NamedTuple):
    goal_index: int
    ending_block: int
    forecast: torch.Tensor
    displacement: torch.Tensor
    continuation: torch.Tensor


class ForecastHandoffPlanningAgent(TimedGoalPlanningAgent):
    """Tie-break fresh candidates against the previous plan's upcoming blocks."""

    def __init__(self, policy_path, device='cuda', *, candidates=32, initial_candidates=None,
                 execute=2, generate=16, temperature=.35, policy_amp=True, consensus_top=1,
                 tie_fraction=.15, log_handoffs=False, **kwargs):
        if candidates != 32 or initial_candidates not in (None, 32):
            raise ValueError('forecast handoff requires one full batch of 32 candidates')
        if execute != 2 or generate != 16 or consensus_top != 1:
            raise ValueError('forecast handoff uses 16 forecast blocks, two emitted blocks, and argmin selection')
        if not 0. <= tie_fraction <= .15:
            raise ValueError('tie_fraction must be between zero and 0.15')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         execute=execute, generate=generate, temperature=temperature,
                         policy_amp=policy_amp, consensus_top=consensus_top, **kwargs)
        self.tie_fraction = tie_fraction
        self.log_handoffs = log_handoffs
        self._handoff_quartiles = torch.tensor((.25, .75), device=self.device, dtype=torch.float32)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._pending_handoff = None
        self._candidate_forecasts = None
        self._episode_seed = seed
        self._median_gap = self.gap.median() if self.gap is not None else None

    def goal_index(self, latent):
        previous = self.index
        current = super().goal_index(latent)
        pending = self._pending_handoff
        if pending is not None and (
            current != previous or current != pending.goal_index or len(self.executed) > pending.ending_block
        ):
            self._pending_handoff = None
        return current

    def _path_cost(self, prediction, goal):
        costs = super()._path_cost(prediction, goal)
        if self.tie_fraction:
            self._candidate_forecasts = prediction[:, self.execute - 1].detach()
        return costs

    def _normalized_clipped(self, blocks):
        raw = (blocks * self._action_std + self._action_mean).clamp(-1., 1.)
        return (raw - self._action_mean) / self._action_std

    def _handoff_winner(self, blocks, costs, native):
        pending = self._pending_handoff
        if pending is None or pending.goal_index != self.index or pending.ending_block != len(self.executed):
            return native

        scale = torch.maximum(self.gap[self.index], .25 * self._median_gap).clamp_min(1e-6)
        error = (self.frames[-1] - pending.forecast).square().sum()
        budget = torch.minimum(.12 * scale, .25 * pending.displacement)
        if not bool(torch.isfinite(scale) & torch.isfinite(pending.displacement) & torch.isfinite(error)
                    & (pending.displacement >= .02 * scale) & (error <= budget)):
            return native

        clipped = self._normalized_clipped(blocks[:, :self.execute])
        mismatch = (clipped - pending.continuation).square().mean(dim=(-1, -2))
        if not bool(torch.isfinite(costs).all() & torch.isfinite(mismatch).all()):
            return native

        lower, upper = torch.quantile(costs, self._handoff_quartiles)
        eligible = costs <= costs[native] + self.tie_fraction * (upper - lower)
        alternative = int(mismatch.masked_fill(~eligible, torch.inf).argmin())
        best = alternative if bool(mismatch[alternative] + 1e-6 < mismatch[native]) else native
        if self.log_handoffs:
            controls = STRIDE * len(self.executed)
            print(f'Forecast handoff seed={self._episode_seed} controls={controls} reference={self.index} '
                  f'changed={int(best != native)} native={native} winner={best}', flush=True)
        return best

    def _select_candidate(self, blocks, costs):
        native = super()._select_candidate(blocks, costs)
        if not self.tie_fraction:
            return native

        best = self._handoff_winner(blocks, costs, native)
        forecast = self._candidate_forecasts[best].float().clone()
        self._candidate_forecasts = None
        displacement = (forecast - self.frames[-1]).square().sum()
        continuation = self._normalized_clipped(blocks[best, self.execute:2 * self.execute])
        self._pending_handoff = _Handoff(self.index, len(self.executed) + self.execute, forecast,
                                         displacement, continuation)
        return best
