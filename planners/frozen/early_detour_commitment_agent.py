"""Follow a forecast-verified early detour in the winning policy trajectory."""

from typing import NamedTuple

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class _Detour(NamedTuple):
    reference: int
    start_block: int
    planned_blocks: int
    error_limit: torch.Tensor
    forecasts: torch.Tensor
    continuation: np.ndarray


class EarlyDetourCommitmentPlanningAgent(TimedGoalPlanningAgent):
    """Allow additional blocks from the winner after live forecast confirmation."""

    def __init__(self, policy_path, device='cuda', *, candidates=32, initial_candidates=None,
                 execute=2, generate=16, temperature=.35, policy_amp=True,
                 detour_commitment=True, log_detours=False, **kwargs):
        if candidates != 32 or initial_candidates not in (None, 32) or execute != 2 or generate != 16:
            raise ValueError('early detour commitment requires one 32-by-16 batch and two ordinary blocks')
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         execute=execute, generate=generate, temperature=temperature,
                         policy_amp=policy_amp, **kwargs)
        self.detour_commitment = detour_commitment
        self.log_detours = log_detours

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._detour = self._detour_forecasts = None
        self._episode_seed = seed
        count = len(self.goals) if self.goals is not None else 0
        self._detour_cutoff = count // 2 if count >= 5 else 0

    def _log_detour(self, event, plan, detail=''):
        if self.log_detours:
            controls = STRIDE * len(self.executed)
            print(f'Early detour {event} seed={self._episode_seed} controls={controls} '
                  f'reference={plan.reference} start_block={plan.start_block} '
                  f'planned_blocks={plan.planned_blocks}{detail}', flush=True)

    def _path_cost(self, prediction, goal):
        costs = super()._path_cost(prediction, goal)
        if self.detour_commitment and self.index < self._detour_cutoff:
            self._detour_forecasts = prediction[:, :7].detach()
        return costs

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        forecasts = self._detour_forecasts
        self._detour_forecasts = None
        if forecasts is None:
            return best

        forecast = forecasts[best].float()
        goal = self.goals[self.index]
        initial = (self.frames[-1] - goal).square().sum()
        errors = (forecast - goal).square().sum(dim=-1)
        eligible = torch.isfinite(initial) & (initial > 0) & torch.isfinite(errors[:2]).all()
        if bool(eligible & (errors[:2] >= 1.025 * initial).all()):
            close = errors[2:] <= .90 * initial
            pairs = (close[:-1] & close[1:]).nonzero()
            if len(pairs):
                end = int(pairs[0, 0]) + 4
                raw = blocks[best, self.execute:end].cpu().numpy() * self.a_std + self.a_mean
                continuation = np.clip(raw, -1., 1.).reshape(-1, STRIDE, RAW_ACTION_DIM)
                self._detour = _Detour(
                    self.index, len(self.executed), end, .12 * initial,
                    forecast[:end - 1].clone(), continuation,
                )
                self._log_detour('planned', self._detour)
        return best

    def goal_index(self, latent):
        current = super().goal_index(latent)
        plan = self._detour
        if plan is None:
            return current

        issued = len(self.executed) - plan.start_block
        if issued >= plan.planned_blocks:
            self._detour = None
        elif current != plan.reference:
            self._detour = None
            self._log_detour('aborted', plan, f' emitted_blocks={issued} reason=goal_change')
        elif issued > 0:
            error = (latent - plan.forecasts[issued - 1]).square().sum()
            if not bool(torch.isfinite(error) & (error <= plan.error_limit)):
                # The ordinary two-block queue stays under the timed planner.
                self._detour = None
                self._log_detour('aborted', plan, f' emitted_blocks={issued} reason=forecast_mismatch')
            elif issued >= self.execute and not self.queue:
                self.queue.append(plan.continuation[issued - self.execute])
                self._log_detour('extended', plan, f' emitted_blocks={issued} next_block={issued + 1}')
        return current
