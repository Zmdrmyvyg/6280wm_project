"""Recover stalled subgoals with plans that helped earlier in this episode."""

from collections import deque
from dataclasses import dataclass

import torch

from planners.frozen.path_cost_agent import PathCostPlanningAgent


@dataclass
class _PlanTrial:
    state: torch.Tensor
    context: torch.Tensor
    plan: torch.Tensor
    goal: int
    starting_distance: float
    smallest_distance: float
    available_at: int = 0


class SubgoalReplayPlanningAgent(PathCostPlanningAgent):
    """Use verified policy outputs and nearby past observations when progress stalls.

    A plan enters episode-local memory only after its executed prefix moves a
    real observation closer to the active goal or actually reaches that goal.
    On a plateau, the planner considers a small number of unchanged remembered
    plans and fresh policy rollouts conditioned on their observed contexts.
    The frozen world model evaluates these and ordinary fresh proposals from
    the same current observation history. Every candidate uses policy outputs.
    """

    def __init__(self, policy_path, device='cuda', candidates=24, recovery_candidates=8,
                 stall_blocks=12, progress_fraction=.08, context_radius=4., memory_size=24,
                 replay_cooldown=12, **kwargs):
        if not isinstance(recovery_candidates, int) or not 1 <= recovery_candidates < candidates:
            raise ValueError('recovery_candidates must leave room for fresh policy proposals')
        if not all(isinstance(value, int) and value >= 1
                   for value in (stall_blocks, memory_size, replay_cooldown)):
            raise ValueError('stall_blocks, memory_size, and replay_cooldown must be positive integers')
        if not 0. < progress_fraction < 1. or not context_radius > 0.:
            raise ValueError('progress_fraction must be in (0, 1) and context_radius must be positive')
        self.recovery_candidates = recovery_candidates
        self.stall_blocks = stall_blocks
        self.progress_fraction = progress_fraction
        self.context_radius = context_radius
        self.memory_size = memory_size
        self.replay_cooldown = replay_cooldown
        super().__init__(policy_path, device, candidates=candidates, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._memory = deque(maxlen=self.memory_size)
        self._pending = None
        self._progress_marker = None
        self._last_progress = 0
        self._block = 0
        self.recovery_decisions = 0
        self.recovery_selections = 0

    def goal_index(self, z):
        previous_goal = self.index
        goal = super().goal_index(z)
        self._block += 1
        distances = (self.goals - z).square().sum(-1)
        # Local distances vary across the reference sequence. The floor keeps
        # near-duplicate subgoals from counting tiny frame shifts as progress.
        pending_goal = self._pending.goal if self._pending else goal
        distance, old_distance, gap, old_gap, typical_gap = torch.stack(
            (distances[goal], distances[pending_goal], self.gap[goal],
             self.gap[pending_goal], self.gap.mean())
        ).cpu().tolist()
        self._current_state = z
        self._current_distance = distance
        self._current_scale = max(gap, .25 * typical_gap, 1e-8)
        if (self._progress_marker is None or goal != previous_goal
                or self._progress_marker - distance >= self.progress_fraction * self._current_scale):
            self._progress_marker = distance
            self._last_progress = self._block

        if self._pending is not None:
            pending = self._pending
            pending.smallest_distance = min(pending.smallest_distance, old_distance)
            if not self.queue:
                scale = max(old_gap, .25 * typical_gap, 1e-8)
                gain = pending.starting_distance - pending.smallest_distance
                if (goal > pending.goal and gain > 0.
                        or gain >= self.progress_fraction * scale):
                    pending.available_at = self._block + self.replay_cooldown
                    self._memory.append(pending)
                self._pending = None
        return goal

    def _nearby_memory(self):
        if self._block - self._last_progress < self.stall_blocks:
            return []
        memory = [entry for entry in self._memory if entry.available_at <= self._block]
        if not memory:
            return []
        states = torch.stack([entry.state for entry in memory])
        distances = (states - self._current_state).square().sum(-1).cpu().tolist()
        ranked = sorted(zip(distances, memory), key=lambda item: item[0])
        cutoff = self.context_radius * self._current_scale
        return [entry for distance, entry in ranked if distance <= cutoff][:2]

    def _propose(self, context):
        self._proposal_context = context[0]
        self._retrieved = self._nearby_memory()
        self._replayed = self._retrieved[:self.recovery_candidates]
        if not self._retrieved:
            self._fresh_count = self._sampled_count = len(context)
            return super()._propose(context)

        self.recovery_decisions += 1
        self._fresh_count = len(context) - self.recovery_candidates
        self._sampled_count = len(context) - len(self._replayed)
        count = self._sampled_count - self._fresh_count
        if count:
            historical = torch.stack([self._retrieved[i % len(self._retrieved)].context for i in range(count)])
            inputs = torch.cat([context[:self._fresh_count], historical])
        else:
            inputs = context[:self._fresh_count]
        sampled = super()._propose(inputs)
        return torch.cat([sampled, torch.stack([entry.plan for entry in self._replayed])])

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        if best >= self._fresh_count:
            self.recovery_selections += 1
        if best >= self._sampled_count:
            self._replayed[best - self._sampled_count].available_at = self._block + self.replay_cooldown
        else:
            if best >= self._fresh_count:
                picked = self._retrieved[(best - self._fresh_count) % len(self._retrieved)]
                picked.available_at = self._block + self.replay_cooldown
            self._pending = _PlanTrial(
                state=self._current_state.clone(), context=self._proposal_context.clone(),
                plan=blocks[best].clone(), goal=self.index, starting_distance=self._current_distance,
                smallest_distance=self._current_distance,
            )
        return best
