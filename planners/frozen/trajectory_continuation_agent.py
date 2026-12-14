"""Score fresh policy samples and a bounded, unmodified policy continuation."""

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.path_cost_agent import PathCostPlanningAgent


class TrajectoryContinuationPlanningAgent(PathCostPlanningAgent):
    """Keep a policy plan while the real observation makes progress toward its goal.

    Proposals use a range of noise temperatures to preserve both reliable
    motions and alternatives. At most one candidate is the untouched suffix of
    a previous winner. Extra policy-generated blocks beyond the scoring horizon
    allow this suffix to be compared at equal horizon without synthetic padding.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, generate=16, execute=2,
                 score_horizon=12, temperature=.35, upper_temperature=.65, hot_after=24,
                 min_progress=.01, consensus_top=1, policy_amp=True, clip_rollouts=False,
                 goal_patience=0, **kwargs):
        if not 2 <= candidates <= 32 or not execute <= score_horizon <= generate:
            raise ValueError('need 2–32 candidates and execute <= score horizon <= generate')
        if not 0 <= temperature <= upper_temperature <= 1:
            raise ValueError('proposal temperatures must be ordered within [0, 1]')
        if not 1 <= consensus_top <= candidates or min_progress < 0 or hot_after < 1:
            raise ValueError('invalid consensus or progress setting')
        if goal_patience < 0:
            raise ValueError('goal patience must be nonnegative')
        super().__init__(policy_path, device, candidates=candidates, generate=generate,
                         execute=execute, temperature=temperature, **kwargs)
        self.score_horizon = score_horizon
        self.hot_after = hot_after
        self.min_progress = min_progress
        self.consensus_top = consensus_top
        self.policy_amp = policy_amp
        self.clip_rollouts = clip_rollouts
        self.goal_patience = goal_patience
        self._sampler_schedule = self._make_sampler_schedule()
        self._temperatures = {
            n: (temperature + (upper_temperature - temperature) *
                torch.linspace(0., 1., n, device=self.device).square())[:, None, None]
            for n in (candidates - 1, candidates)
        }
        self._hot_temperatures = {
            n: torch.lerp(value, torch.ones_like(value), .40)
            for n, value in self._temperatures.items()
        }
        if clip_rollouts:
            self._action_mean = torch.as_tensor(self.a_mean, device=self.device)
            self._action_std = torch.as_tensor(self.a_std, device=self.device)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._winner = None
        self._winner_goal = -1
        self._winner_distance = None
        self._best_observed = float('inf')
        self._last_goal = -1
        self._stalled = 0

    def _observe_goal(self, latent):
        goal_index = self.goal_index(latent)
        goal = self.goals[goal_index]
        distance = float((latent - goal).square().sum())
        if goal_index != self._last_goal or distance < (1 - self.min_progress) * self._best_observed:
            self._best_observed = distance
            self._stalled = 0
        else:
            self._stalled += 1
        self._last_goal = goal_index
        if self.goal_patience and self._stalled >= self.goal_patience and goal_index + 1 < len(self.goals):
            # Only skip when the actual observation is already closer to the next target.
            following = self.goals[goal_index + 1]
            next_distance = float((latent - following).square().sum())
            if next_distance < distance:
                self.index += 1
                self._last_goal = self.index
                self._best_observed = next_distance
                self._stalled = 0
                return following, next_distance
        return goal, distance

    def _fresh_plans(self, context, count):
        temperatures = self._hot_temperatures if self._stalled >= self.hot_after else self._temperatures
        actions = torch.randn(count, self.generate, self.policy.cfg.action_dim, device=self.device,
                              generator=self.generator) * temperatures[count]
        context = context[None].expand(count, -1, -1)
        if self.policy_amp:
            with self._autocast():
                return self._integrate(context, actions)
        return self._integrate(context, actions)

    def _integrate(self, context, actions):
        for time, delta in self._sampler_schedule:
            velocity = self.policy(context, actions, time.expand(len(actions), -1)).float()
            actions = actions + delta[None, :, None] * velocity
        return actions

    def _select_candidate(self, blocks, costs):
        if self.consensus_top == 1:
            return super()._select_candidate(blocks, costs)
        top = torch.topk(costs, self.consensus_top, largest=False, sorted=True).indices
        first = blocks[top, 0].float()
        return int(top[(first - first.mean(0)).square().sum(-1).argmin()])

    def _replan(self, goal, distance):
        can_continue = (self._winner is not None and len(self._winner) >= self.score_horizon
                        and self._winner_goal == self.index
                        and distance < (1 - self.min_progress) * self._winner_distance)
        padding = [self.history[0]] * (self.policy.cfg.context - len(self.history))
        context = torch.stack(padding + self.history)
        new = self._fresh_plans(context, self.candidates - int(can_continue))
        trajectories = new[:, :self.score_horizon]
        if can_continue:
            trajectories = torch.cat((trajectories, self._winner[None, :self.score_horizon]))
        planned = trajectories
        if self.clip_rollouts:
            raw = (planned * self._action_std + self._action_mean).clamp(-1, 1)
            planned = (raw - self._action_mean) / self._action_std
        past = self.executed[-(len(self.frames) - 1):] if len(self.frames) > 1 else []
        if past:
            planned = torch.cat((torch.stack(past)[None].expand(self.candidates, -1, -1), planned), dim=1)
        frames = torch.stack(self.frames)[None].expand(self.candidates, -1, -1)
        with self._autocast():
            prediction = self.encoder.rollout(frames, self.encoder.action_encoder(planned), self.score_horizon)
        self.last_distance = self._path_cost(prediction, goal)
        best = self._select_candidate(trajectories, self.last_distance)
        winner = new[best] if best < len(new) else self._winner
        self._winner = winner[self.execute:].clone()
        self._winner_distance = distance
        self._winner_goal = self.index
        raw = winner[:self.execute].cpu().numpy() * self.a_std + self.a_mean
        self.queue = list(np.clip(raw, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM))

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        latent = self._encode(frame[None])[0]
        self.frames = (self.frames + [latent])[-self.encoder.cfg.context:]
        normal = (latent - self.z_mean) / self.z_std
        self.history = (self.history + [normal])[-self.policy.cfg.context:]
        goal, distance = self._observe_goal(latent)
        if not self.queue:
            self._replan(goal, distance)
        action = self.queue.pop(0)
        encoded = (action.reshape(-1) - self.a_mean) / self.a_std
        self.executed = (self.executed + [torch.from_numpy(encoded).to(self.device)])[-self.encoder.cfg.context:]
        return action
