"""Goal planning with optional trajectory scores and rollout consistency checks."""

import numpy as np
import torch

from .scoring import trajectory_cost
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


class TrajectoryPlanningAgent(GoalPlanningAgent):
    """Rank fresh policy samples using terminal, trajectory, or ordered-goal costs."""

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, *,
                 scoring='terminal', clip_rollout=False, goal_confirmation=1,
                 replan_on_goal_change=False, **kwargs):
        if scoring not in ('terminal', 'trajectory', 'ordered'):
            raise ValueError('scoring must be terminal, trajectory, or ordered')
        if not isinstance(goal_confirmation, int) or goal_confirmation < 1:
            raise ValueError('goal_confirmation must be a positive integer')
        super().__init__(policy_path, device, candidates, tau, **kwargs)
        self.scoring = scoring
        self.clip_rollout = clip_rollout
        self.goal_confirmation = goal_confirmation
        self.replan_on_goal_change = replan_on_goal_change
        if self.clip_rollout:
            self._action_mean = torch.as_tensor(self.a_mean, device=device)
            self._action_std = torch.as_tensor(self.a_std, device=device)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._goal_hits = 0

    def goal_index(self, z):
        if self.goal_confirmation == 1:
            return super().goal_index(z)
        if self.index < len(self.goals) - 1 and (
            (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]
        ):
            self._goal_hits += 1
            if self._goal_hits == self.goal_confirmation:
                self.index += 1
                self._goal_hits = 0
        else:
            self._goal_hits = 0
        return self.index

    def _sample_candidates(self, policy_context):
        context = policy_context[None].expand(self.candidates, -1, -1)
        return self.policy.sample(context, self.generate, self.n_steps, self.lag, self.generator)

    def _score_predictions(self, predictions):
        if self.scoring == 'terminal':
            return (predictions[:, -1].float() - self.goals[self.index]).square().sum(-1)
        return trajectory_cost(predictions, self.goals, self.index, self.scoring)

    def _best_candidate(self, blocks):
        count = len(blocks)
        if count == 1:
            return 0
        if self.clip_rollout:
            raw = (blocks * self._action_std + self._action_mean).clamp(-1, 1)
            blocks = (raw - self._action_mean) / self._action_std
        past = self.executed[-(len(self.frames) - 1):] if len(self.frames) > 1 else []
        if past:
            blocks = torch.cat([torch.stack(past)[None].expand(count, -1, -1), blocks], dim=1)
        frames = torch.stack(self.frames)[None].expand(count, -1, -1)
        with self._autocast():
            predictions = self.encoder.rollout(frames, self.encoder.action_encoder(blocks), self.generate)
        self.last_distance = self._score_predictions(predictions)
        return int(self.last_distance.argmin())

    def _plan(self, policy_context):
        blocks = self._sample_candidates(policy_context)
        return blocks[self._best_candidate(blocks)]

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        self.frames = (self.frames + [z])[-self.encoder.cfg.context:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        previous_index = self.index
        self.goal_index(z)
        if self.replan_on_goal_change and self.index != previous_index:
            self.queue.clear()
        if not self.queue:
            padding = [self.history[0]] * (self.policy.cfg.context - len(self.history))
            plan = self._plan(torch.stack(padding + self.history))
            raw = np.clip(plan[:self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block
