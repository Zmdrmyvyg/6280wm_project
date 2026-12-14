"""Sample and replay released-policy plans from exact episode references."""

from collections import defaultdict, deque
from contextlib import nullcontext

import numpy as np
import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ReferenceLibraryPlanningAgent(TimedGoalPlanningAgent):
    """Offer reference-state actions when the live policy stalls.

    Earlier official reference frames can show a hand ready to grasp or hold
    a box. Their exact encodings condition some frozen-policy proposals on a
    plateau, while most proposals continue to use the actual observations.
    The best generated reference plans enter a small episode-local library
    and can be reconsidered once. All fresh and stored plans are reranked by
    the official world model from the real observation and action history.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 reference_candidates=12, replay_candidates=4, reference_lookback=3,
                 stall_blocks=9, min_progress=.08, reference_temperature=.35, **kwargs):
        if not isinstance(candidates, int) or not 2 <= candidates <= 32:
            raise ValueError('reference-library planning needs between 2 and 32 candidates')
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('reference-library planning uses one shared candidate batch')
        if not isinstance(reference_candidates, int) or not 1 <= reference_candidates <= candidates // 2:
            raise ValueError('reference proposals may use at most half of the candidate budget')
        if not isinstance(replay_candidates, int) or not 0 <= replay_candidates < reference_candidates:
            raise ValueError('replay must leave at least one slot for a new reference proposal')
        if not all(isinstance(value, int) and value >= 1
                   for value in (reference_lookback, stall_blocks)):
            raise ValueError('reference lookback and stall length must be positive integers')
        if not 0 < min_progress < 1 or not 0 < reference_temperature <= 1:
            raise ValueError('invalid progress threshold or reference temperature')
        self.reference_candidates = reference_candidates
        self.replay_candidates = replay_candidates
        self.reference_lookback = reference_lookback
        self.stall_blocks = stall_blocks
        self.min_progress = min_progress
        self.reference_temperature = reference_temperature
        super().__init__(policy_path, device, candidates=candidates,
                         initial_candidates=candidates, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._references = None
        self._gap_floor = 1e-6
        if self.goals is not None:
            initial = self._encode(np.asarray(init_frame)[None])
            refs = torch.cat((initial, self.goals))
            self._references = (refs - self.z_mean) / self.z_std
            self._gap_floor = max(1e-6, .25 * float(self.gap.median()))
        self._library = defaultdict(lambda: deque(maxlen=3))
        self._progress_marker = None
        self._without_progress = 0
        self.reference_decisions = 0
        self.reference_selections = 0
        self.replay_selections = 0

    def goal_index(self, latent):
        previous = self.index
        goal = super().goal_index(latent)
        error = float((self.goals[goal] - latent).square().sum())
        scale = max(float(self.gap[goal]), self._gap_floor)
        if (previous != goal or self._progress_marker is None
                or self._progress_marker - error >= self.min_progress * scale):
            self._progress_marker = error
            self._without_progress = 0
        else:
            self._without_progress += 1
        return goal

    def _decode_contexts(self, noise, contexts):
        blocks = noise
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule:
                velocity = self.policy(contexts, blocks, time.expand(len(noise), -1)).float()
                blocks = blocks + delta[None, :, None] * velocity
        return blocks

    def _search(self, context, goal, history, past):
        self._reference_start = self._replay_start = self.candidates
        if self._without_progress < self.stall_blocks:
            return super()._search(context, goal, history, past)

        self.reference_decisions += 1
        # Row zero is the real initial image. Row self.index is the supplied
        # reference immediately before the currently active subgoal.
        stop = max(-1, self.index - self.reference_lookback)
        anchors = list(range(self.index, stop, -1))
        replay = []
        for slot in range(self.replay_candidates):
            saved = self._library[anchors[slot % len(anchors)]]
            if saved:
                replay.append(saved.popleft())

        normal_count = self.candidates - self.reference_candidates
        ref_count = self.reference_candidates - len(replay)
        self._reference_start = normal_count
        self._replay_start = normal_count + ref_count
        ref_rows = [anchors[i % len(anchors)] for i in range(ref_count)]
        ref_contexts = self._references[ref_rows, None].expand(-1, len(context), -1)
        contexts = torch.cat((context[None].expand(normal_count, -1, -1), ref_contexts))
        ref_shape = (ref_count, self.generate, self.policy.cfg.action_dim)
        ref_noise = torch.randn(ref_shape, device=self.device, generator=self.generator)
        noise = torch.cat((self._noise(normal_count), self.reference_temperature * ref_noise))
        blocks = self._decode_contexts(noise, contexts)
        if replay:
            blocks = torch.cat((blocks, torch.stack(replay)))
        costs = self._score(blocks, goal, history, past)

        for slot, anchor in enumerate(anchors[:ref_count]):
            indices = torch.arange(normal_count + slot, self._replay_start, len(anchors),
                                   device=self.device)
            best = indices[costs[indices].argmin()]
            self._library[anchor].append(blocks[best].clone())
        return blocks, costs

    def _select_candidate(self, blocks, costs):
        best = super()._select_candidate(blocks, costs)
        if best >= self._reference_start:
            self.reference_selections += 1
        if best >= self._replay_start:
            self.replay_selections += 1
        return best
