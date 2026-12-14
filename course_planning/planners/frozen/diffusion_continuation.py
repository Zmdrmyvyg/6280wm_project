"""Recondition a previous action plan with the frozen diffusion policy."""

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


class DiffusionContinuationPlanningAgent(GoalPlanningAgent):
    """Compare fresh plans, the shifted winner, and reconditioned warm plans.

    Reconditioned plans start partway through the policy's flow schedule,
    using the shifted winner as the clean action sequence. The remaining
    integration steps adapt those proposals to the latest observed frame.
    The world model ranks every plan by terminal subgoal distance.
    """

    def __init__(self, policy_path, device='cuda', *, candidates=32, warm_candidates=4,
                 warm_steps=4, max_reuse=15, n_steps=10, execute=1, seed=0, **kwargs):
        if not isinstance(candidates, int) or not 2 <= candidates <= 32:
            raise ValueError('candidates must be an integer from 2 to 32')
        if not isinstance(warm_candidates, int) or not 1 <= warm_candidates < candidates:
            raise ValueError('warm_candidates must be positive and smaller than candidates')
        if not isinstance(warm_steps, int) or not 1 <= warm_steps <= n_steps:
            raise ValueError('warm_steps must be an integer from 1 to n_steps')
        if not isinstance(max_reuse, int) or max_reuse < 1:
            raise ValueError('max_reuse must be a positive integer')
        if execute != 1:
            raise ValueError('diffusion continuation requires execute=1')

        self._warm_generator = torch.Generator(device)
        self._seed_warm_generator(seed)
        super().__init__(policy_path, device, candidates=candidates, n_steps=n_steps, execute=execute,
                         seed=seed, **kwargs)
        if self.generate < 2:
            raise ValueError('diffusion continuation requires generate >= 2')
        self.warm_candidates = warm_candidates
        self.max_reuse = max_reuse
        self._hold = torch.as_tensor(-self.a_mean / self.a_std, device=device)[None]
        times = torch.arange(warm_steps, -1, -1, device=device, dtype=torch.float32) / n_steps
        self._warm_start = times[0]
        self._warm_schedule = tuple(zip(times[:-1].unbind(), (times[1:] - times[:-1]).unbind()))

    def _seed_warm_generator(self, seed):
        # Keep warm proposals from consuming the random stream for fresh policy samples.
        self._warm_generator.manual_seed((int(seed) % (1 << 64)) ^ 0x9E3779B97F4A7C15)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        if seed is not None:
            self._seed_warm_generator(seed)
        self._previous_plan = None
        self._consecutive_reuses = 0
        self._warm_decisions = 0
        self._shifted_wins = 0
        self._reconditioned_wins = 0

    def _recondition(self, shifted, context, count):
        shape = (count, self.generate, self.policy.cfg.action_dim)
        eps = torch.randn(shape, device=self.device, generator=self._warm_generator)
        blocks = torch.lerp(shifted[None], eps, self._warm_start)
        context = context[None].expand(count, -1, -1)
        for time, delta in self._warm_schedule:
            velocity = self.policy(context, blocks, time.expand(count, self.generate)).float()
            blocks = blocks + delta * velocity
        return blocks

    def _sample_plans(self, context):
        can_shift = self._previous_plan is not None and self._consecutive_reuses < self.max_reuse
        fresh_count = self.candidates - self.warm_candidates if can_shift else self.candidates
        policy_context = context[None].expand(fresh_count, -1, -1)
        fresh = self.policy.sample(policy_context, self.generate, self.n_steps, self.lag, self.generator)
        if not can_shift:
            return fresh, fresh_count

        shifted = torch.cat([self._previous_plan[1:], self._hold], dim=0)
        proposals = [fresh, shifted[None]]
        if self.warm_candidates > 1:
            proposals.append(self._recondition(shifted, context, self.warm_candidates - 1))
        self._warm_decisions += 1
        return torch.cat(proposals, dim=0), fresh_count

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        latent = self._encode(frame[None])[0]
        self.frames = (self.frames + [latent])[-self.encoder.cfg.context:]
        normalized = (latent - self.z_mean) / self.z_std
        self.history = (self.history + [normalized])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(latent)]
        padding = [self.history[0]] * (self.policy.cfg.context - len(self.history))
        blocks, fresh_count = self._sample_plans(torch.stack(padding + self.history))

        past = self.executed[len(self.executed) - len(self.frames) + 1:]
        count = len(blocks)
        actions = torch.cat([torch.stack(past)[None].expand(count, -1, -1), blocks], dim=1) if past else blocks
        frames = torch.stack(self.frames)[None].expand(count, -1, -1)
        with self._autocast():
            prediction = self.encoder.rollout(frames, self.encoder.action_encoder(actions), self.generate)
        self.last_distance = (prediction[:, -1].float() - goal).square().sum(-1)
        best = int(self.last_distance.argmin())
        self._shifted_wins += best == fresh_count
        self._reconditioned_wins += best > fresh_count
        self._consecutive_reuses = self._consecutive_reuses + 1 if best >= fresh_count else 0
        chosen = blocks[best]
        self._previous_plan = chosen.clone()

        raw = np.clip(chosen[0].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
        self.executed.append(torch.from_numpy((raw - self.a_mean) / self.a_std).to(self.device))
        return raw.reshape(STRIDE, RAW_ACTION_DIM)

    def episode_diagnostics(self):
        return {
            'warm_decisions': self._warm_decisions,
            'shifted_wins': self._shifted_wins,
            'reconditioned_wins': self._reconditioned_wins,
        }
