"""Sample Euler and midpoint trajectories in one frozen-policy batch."""

import json
import math
from contextlib import nullcontext

import torch

from assignment.training.data.cache import STRIDE
from planners.frozen.midpoint_policy_agent import MidpointPolicyPlanningAgent


class MixedSolverPlanningAgent(MidpointPolicyPlanningAgent):
    """Use both solvers with the same number of policy calls and rollouts.

    Each candidate is assigned one solver from the first noise level through
    the final action chunk. The frozen policy accepts each candidate's own
    noise levels within a single forward batch. The timed planner scores all
    candidates in one world-model rollout and executes its usual winning prefix.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, midpoint_candidates=None,
                 log_solver_supply=True, **kwargs):
        if not isinstance(candidates, int) or not 2 <= candidates <= 32:
            raise ValueError('mixed integration requires two to 32 candidates')
        if midpoint_candidates is None:
            midpoint_candidates = candidates // 2
        if not isinstance(midpoint_candidates, int) or not 1 <= midpoint_candidates < candidates:
            raise ValueError('each solver requires at least one candidate')
        super().__init__(policy_path, device, candidates=candidates, **kwargs)

        euler_candidates = candidates - midpoint_candidates
        self._euler_candidates = euler_candidates
        self._log_solver_supply = log_solver_supply and self.execute == 2
        self._uses_midpoint = (torch.arange(candidates, device=self.device) >= euler_candidates)[:, None, None]

        def by_solver(euler, midpoint):
            return torch.cat((euler.expand(euler_candidates, self.generate),
                              midpoint.expand(midpoint_candidates, self.generate)))

        self._mixed_schedule = []
        for step, (midpoint_start, midpoint_middle) in enumerate(self._midpoint_schedule):
            (euler_start, first_delta), (euler_middle, second_delta) = self._sampler_schedule[2 * step:2 * step + 2]
            midpoint_delta = midpoint_start.new_tensor(self._midpoint_delta)
            self._mixed_schedule.append((
                by_solver(euler_start, midpoint_start),
                by_solver(euler_middle, midpoint_middle),
                by_solver(first_delta, .5 * midpoint_delta).unsqueeze(-1),
                by_solver(second_delta, midpoint_delta).unsqueeze(-1),
            ))

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._supply_seed = seed
        self._supply_forecast = None
        self._supply_pending = None

    def _decode(self, noise, context):
        if len(noise) != self.candidates:
            raise ValueError('mixed integration decodes the full candidate batch')
        context = context[None].expand(self.candidates, -1, -1)
        actions = noise
        with self._autocast() if self.policy_amp else nullcontext():
            for start, middle, first_delta, second_delta in self._mixed_schedule:
                first_slope = self.policy(context, actions, start).float()
                intermediate = actions + first_delta * first_slope
                second_slope = self.policy(context, intermediate, middle).float()
                # Euler advances from the intermediate state. Midpoint uses it
                # to evaluate the slope and advances from the original state.
                base = torch.where(self._uses_midpoint, actions, intermediate)
                actions = base + second_delta * second_slope
        return actions

    def _path_cost(self, prediction, goal):
        costs = super()._path_cost(prediction, goal)
        if (self._log_solver_supply and self._supply_seed is not None
                and len(self.frames) == self.encoder.cfg.context):
            initial_error = (self.frames[-1] - goal).square().sum()
            errors = (prediction[:, self.execute - 1].float() - goal).square().sum(dim=-1)
            euler, midpoint = errors.split((self._euler_candidates, self.candidates - self._euler_candidates))
            useful = .90 * initial_error
            self._supply_forecast = errors, torch.stack((
                initial_error, euler.min(), midpoint.min(),
                (euler <= useful).sum(), (midpoint <= useful).sum(),
            ))
        return costs

    def _select_candidate(self, blocks, costs):
        selected = super()._select_candidate(blocks, costs)
        if self._supply_forecast is not None:
            errors, summary = self._supply_forecast
            self._supply_forecast = None
            selected_stats = torch.cat((summary, errors[selected:selected + 1]))
            self._supply_pending = self.index, len(self.executed), selected, selected_stats
        return selected

    def goal_index(self, latent):
        current = super().goal_index(latent)
        if self._supply_pending is not None:
            reference, started, selected, summary = self._supply_pending
            if len(self.executed) == started + self.execute:
                self._supply_pending = None
                real_error = (latent - self.goals[reference]).square().sum()
                stats = torch.cat((summary, real_error.reshape(1))).tolist()
                if all(math.isfinite(value) for value in stats) and stats[0] > 0:
                    initial, euler, midpoint, euler_count, midpoint_count, expected, real = stats
                    event = dict(episode_seed=int(self._supply_seed), reference=int(reference), next_reference=int(current),
                                 start_control=STRIDE * started, end_control=STRIDE * len(self.executed),
                                 initial_error=initial, euler_best_error=euler, midpoint_best_error=midpoint,
                                 euler_useful=int(euler_count), midpoint_useful=int(midpoint_count),
                                 selected_solver='euler' if selected < self._euler_candidates else 'midpoint',
                                 selected_forecast_error=expected, realized_error=real)
                    print('SOLVER_SUPPLY ' + json.dumps(event, separators=(',', ':'), allow_nan=False), flush=True)
            elif current != reference:
                self._supply_pending = None
        return current
