"""Bounded, diverse continuation bank for a frozen policy/model."""

from math import isfinite

import torch

from .trajectory import TrajectoryPlanningAgent


class BankContinuationPlanningAgent(TrajectoryPlanningAgent):
    """Rescore fresh proposals and several aged suffixes from real observations.

    A plan's age is the number of shifts since its original fresh proposal. Each
    replan samples the usual fresh batch exactly once and performs at most one
    pooled world-model rollout. Retention favors the selected plan and a fresh
    alternative, then fills by score subject to deterministic action diversity.
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, *,
                 execute=1, bank_size=4, max_plan_age=15, diversity_rms=.15, **kwargs):
        if execute != 1:
            raise ValueError('bank continuation requires execute=1')
        if not isinstance(candidates, int) or isinstance(candidates, bool) or candidates < 1:
            raise ValueError('candidates must be a positive integer')
        if not isinstance(bank_size, int) or isinstance(bank_size, bool) or not 1 <= bank_size <= 4:
            raise ValueError('bank_size must be an integer between 1 and 4')
        if not isinstance(max_plan_age, int) or isinstance(max_plan_age, bool) or max_plan_age < 1:
            raise ValueError('max_plan_age must be a positive integer')
        if not isfinite(diversity_rms) or diversity_rms <= 0:
            raise ValueError('diversity_rms must be finite and positive')
        self.bank_size = bank_size
        self.max_plan_age = max_plan_age
        self.diversity_rms = diversity_rms
        super().__init__(policy_path, device, candidates, tau, execute=execute, **kwargs)
        if self.generate < 2:
            raise ValueError('bank continuation requires generate >= 2')
        self._hold = torch.as_tensor(-self.a_mean / self.a_std, device=device)[None]

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        # Each entry is (original-or-shifted plan, number of shifts since fresh).
        self._bank = []
        self._bank_goal_index = None
        self.continuation_proposed = 0
        self.continuation_selected = 0
        self.bank_candidates_scored = 0
        self.bank_expired = 0
        self.bank_duplicates_pruned = 0
        self.bank_fresh_alternatives_retained = 0
        self.bank_max_selected_age = 0
        self.bank_max_size = 0
        self.bank_goal_changes = 0

    def _candidate_pool(self, fresh):
        max_age = min(self.max_plan_age, self.generate - 1)
        shifted, ages = [], []
        for plan, age in self._bank:
            if age + 1 > max_age:
                self.bank_expired += 1
                continue
            shifted.append(torch.cat([plan[1:], self._hold], dim=0))
            ages.append(age + 1)
        if not shifted:
            return fresh, [0] * len(fresh)

        warm = torch.stack(shifted)
        all_blocks = torch.cat([fresh, warm])
        # Exact duplicates, including all-hold suffixes, add no alternative.
        # Transfer the small equality matrix once instead of many scalar tests.
        duplicate = (warm[:, None] == all_blocks[None]).flatten(2).all(-1).cpu().tolist()
        kept = []
        for index, row in enumerate(duplicate):
            if any(row[:len(fresh)]) or any(row[len(fresh) + prior] for prior in kept):
                self.bank_duplicates_pruned += 1
            else:
                kept.append(index)
        if not kept:
            return fresh, [0] * len(fresh)
        return torch.cat([fresh, warm[kept]]), [0] * len(fresh) + [ages[index] for index in kept]

    def _retain(self, blocks, ages, best):
        max_age = min(self.max_plan_age, self.generate - 1)
        eligible = [index for index, age in enumerate(ages) if age < max_age]
        self.bank_expired += len(ages) - len(eligible)
        if len(blocks) == 1:
            ranked = [0]
        else:
            ranked = self.last_distance.argsort(stable=True).cpu().tolist()

        # Compare only future, non-padding action blocks. A different action at
        # the block just executed does not make two identical suffixes diverse.
        width = min(4, self.generate - 1)
        suffix = blocks[:, 1:1 + width].float()
        squared = (suffix[:, None] - suffix[None]).square().mean(-1)
        remaining = torch.tensor([min(width, self.generate - age - 1) for age in ages],
                                 device=blocks.device)
        lengths = torch.minimum(remaining[:, None], remaining[None])
        valid = torch.arange(width, device=blocks.device) < lengths[..., None]
        distances = ((squared * valid).sum(-1) / lengths.clamp_min(1)).sqrt().cpu().tolist()
        retained = []

        def add(index):
            if index not in eligible or index in retained or len(retained) >= self.bank_size:
                return False
            if any(distances[index][other] < self.diversity_rms for other in retained):
                return False
            retained.append(index)
            return True

        add(best)
        # A fresh alternative gets a reserved opportunity before other warm
        # plans consume capacity. If none is diverse, leave the rule unchanged.
        for index in ranked:
            if index < self.candidates and index != best and add(index):
                self.bank_fresh_alternatives_retained += 1
                break
        for index in ranked:
            add(index)
        self._bank = [(blocks[index].detach().clone(), ages[index]) for index in retained]
        self.bank_max_size = max(self.bank_max_size, len(self._bank))

    def _plan(self, policy_context):
        if self._bank_goal_index is not None and self.index != self._bank_goal_index:
            self.bank_goal_changes += 1
        self._bank_goal_index = self.index
        fresh = self._sample_candidates(policy_context)
        blocks, ages = self._candidate_pool(fresh)
        warm_count = len(blocks) - len(fresh)
        self.continuation_proposed += int(warm_count > 0)
        self.bank_candidates_scored += warm_count
        # Inherited scorer uses actual current frames/executed history. No
        # previous prediction or score is reused, including after goal changes.
        best = self._best_candidate(blocks)
        if best >= len(fresh):
            self.continuation_selected += 1
            self.bank_max_selected_age = max(self.bank_max_selected_age, ages[best])
        self._retain(blocks, ages, best)
        return blocks[best]

    def episode_diagnostics(self):
        return {
            'continuation_proposed': self.continuation_proposed,
            'continuation_selected': self.continuation_selected,
            'bank_candidates_scored': self.bank_candidates_scored,
            'bank_expired': self.bank_expired,
            'bank_duplicates_pruned': self.bank_duplicates_pruned,
            'bank_fresh_alternatives_retained': self.bank_fresh_alternatives_retained,
            'bank_max_selected_age': self.bank_max_selected_age,
            'bank_max_size': self.bank_max_size,
            'bank_goal_changes': self.bank_goal_changes,
        }
