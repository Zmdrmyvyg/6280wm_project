"""Reuse finger input noise from policy prefixes that made observed progress."""

from collections import deque
from dataclasses import dataclass

import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.antithetic_policy_agent import AntitheticPolicyPlanningAgent


@dataclass(frozen=True)
class _FingerTrial:
    goal: int
    distance_before: float
    blocks_before: int
    noise: torch.Tensor


class GraspNoiseMemoryPlanningAgent(AntitheticPolicyPlanningAgent):
    """Nudge the denoising inputs on a plateau with episode-local memory.

    Remember only the finger coordinates of a selected policy noise prefix
    after the corresponding executed action prefix measurably improves the
    observed latent distance to the same active reference. On a stall, blend
    some of this noise into existing mirrored slots, or ordinary slots when
    mirroring is disabled. Wrist and later inputs keep their original noise.
    The frozen policy decodes every complete proposal from the
    live observation, and the original world-model ranking selects a plan.
    The retrieval signal is improvement in observed latent distance.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, memory_candidates=8,
                 memory_size=8, stall_blocks=9, progress_fraction=.10,
                 memory_weight=.45, maximum_shift=.75, **kwargs):
        if not isinstance(memory_candidates, int) or not 0 <= memory_candidates <= 8:
            raise ValueError('memory candidates must be between zero and eight')
        if not all(isinstance(value, int) and value >= 1 for value in (memory_size, stall_blocks)):
            raise ValueError('memory size and stall duration must be positive integers')
        if not 0. < progress_fraction < 1. or not 0. < memory_weight <= .5 or not 0. < maximum_shift <= 1.:
            raise ValueError('invalid progress or noise blending settings')
        super().__init__(policy_path, device, candidates=candidates, **kwargs)
        if self.policy.cfg.action_dim != STRIDE * RAW_ACTION_DIM:
            raise ValueError('the policy must use the released wrist and finger block layout')
        self.memory_candidates = memory_candidates
        self.stall_blocks = stall_blocks
        self.progress_fraction = progress_fraction
        self.memory_weight = memory_weight
        self.maximum_shift = maximum_shift
        self._memory = deque(maxlen=memory_size)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        # The base class also resets once during construction.
        if hasattr(self, '_memory'):
            self._memory.clear()
        self._pending = None
        self._plan_noise = None
        self._progress_marker = None
        self._observed_distance = None
        self._without_progress = 0
        self._gap_scales = None
        if self.gap is not None:
            gaps = self.gap.tolist()
            gap_floor = max(1e-6, .25 * float(self.gap.median()))
            self._gap_scales = [max(gap, gap_floor) for gap in gaps]
        self.memory_decisions = 0
        self.memory_selections = 0
        self.last_memory_slots = 0

    def goal_index(self, latent):
        previous = self.index
        active = super().goal_index(latent)
        self._observed_distance = distance = float((latent - self.goals[active]).square().sum())
        threshold = self.progress_fraction * self._gap_scales[active]
        if (previous != active or self._progress_marker is None
                or self._progress_marker - distance >= threshold):
            self._progress_marker = distance
            self._without_progress = 0
        else:
            self._without_progress += 1

        trial = self._pending
        if trial is not None:
            if active != trial.goal:
                self._pending = None
            elif len(self.executed) - trial.blocks_before == self.execute:
                if trial.distance_before - distance >= threshold:
                    self._memory.append(trial)
                self._pending = None
        return active

    def _noise(self, count):
        noise = super()._noise(count)
        self.last_memory_slots = 0
        pairs = int(count * self.paired_fraction // 2)
        eligible_slots = pairs if self.paired_fraction else count // 2
        slots = min(self.memory_candidates, eligible_slots)
        if slots and self._memory and self._without_progress >= self.stall_blocks:
            # Favor recent entries from the current transition, then other
            # recent progress in the same episode. Do not consume new RNG.
            recent = sorted(reversed(self._memory), key=lambda trial: trial.goal != self.index)
            remembered = torch.stack([recent[i % len(recent)].noise for i in range(slots)])
            noise = noise.clone()
            fingers = noise[-slots:, :self.execute].unflatten(-1, (STRIDE, RAW_ACTION_DIM))[..., 3:]
            limit = self.maximum_shift * self.temperature
            fingers.add_((self.memory_weight * (remembered - fingers)).clamp(-limit, limit))
            self.last_memory_slots = slots
            self.memory_decisions += 1
        self._plan_noise = noise
        return noise

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        if best >= self.candidates - self.last_memory_slots:
            self.memory_selections += 1
        if self.memory_candidates:
            noise = self._plan_noise[best, :self.execute].unflatten(-1, (STRIDE, RAW_ACTION_DIM))[..., 3:]
            self._pending = _FingerTrial(self.index, self._observed_distance, len(self.executed), noise.clone())
        self._plan_noise = None
        return best
