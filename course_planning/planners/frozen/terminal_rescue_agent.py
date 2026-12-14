"""Offer a different frozen-policy motion after a terminal waypoint stall."""

from contextlib import nullcontext

import torch

from planners.frozen.antithetic_policy_agent import AntitheticPolicyPlanningAgent


class TerminalRescuePlanningAgent(AntitheticPolicyPlanningAgent):
    """Reserve mirrored pairs for a missing reference transition late in an episode.

    Before rescue, the antithetic planner's sampling and ranking are unchanged.
    During rescue, selected pairs use a context blended toward a supplied
    reference. The whole batch still starts world-model rollout from the actual
    observation history, and the final waypoint remains active.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, rescue_candidates=8,
                 terminal_age=12, stall_blocks=8, rescue_blocks=12, cooldown_blocks=10,
                 max_rescues=2, reference_window=8, reference_weight=.45,
                 phase_weight=.25, progress_fraction=.08, forecast_guard=.15,
                 temperature=.35, execute=2, policy_amp=True, **kwargs):
        if not isinstance(candidates, int) or not 1 <= candidates <= 32:
            raise ValueError('candidates must be an integer from 1 to 32')
        if (not isinstance(rescue_candidates, int) or rescue_candidates < 0
                or rescue_candidates % 2 or rescue_candidates >= candidates):
            raise ValueError('rescue needs complete noise pairs and must leave live candidates')
        lengths = (terminal_age, stall_blocks, rescue_blocks, cooldown_blocks)
        if not all(isinstance(length, int) and length >= 1 for length in lengths):
            raise ValueError('terminal, stall, rescue and cooldown lengths must be positive integers')
        if not isinstance(max_rescues, int) or max_rescues < 0:
            raise ValueError('max_rescues must be a nonnegative integer')
        if not isinstance(reference_window, int) or reference_window < 2:
            raise ValueError('reference_window must contain at least two intervals')
        if not 0. < reference_weight <= 1. or not 0. <= phase_weight <= .5:
            raise ValueError('invalid reference blend or phase score weight')
        if not 0. < progress_fraction < 1. or not 0. < forecast_guard <= 1.:
            raise ValueError('progress and forecast thresholds must be in (0, 1]')
        self.rescue_candidates = rescue_candidates
        self.terminal_age = terminal_age
        self.stall_blocks = stall_blocks
        self.rescue_blocks = rescue_blocks
        self.cooldown_blocks = cooldown_blocks
        self.max_rescues = max_rescues
        self.reference_window = reference_window
        self.reference_weight = reference_weight
        self.phase_weight = phase_weight
        self.progress_fraction = progress_fraction
        self.forecast_guard = forecast_guard
        super().__init__(policy_path, device, candidates=candidates, temperature=temperature,
                         execute=execute, policy_amp=policy_amp, **kwargs)

        pairs = int(candidates * self.paired_fraction // 2)
        half = rescue_candidates // 2
        if half > pairs:
            raise ValueError('rescue_candidates exceeds the available mirrored noise pairs')
        positive = torch.arange(pairs - half, pairs, device=self.device)
        self._rescue_slots = torch.cat((positive, positive + candidates - pairs))
        self._live_slots = torch.ones(candidates, dtype=torch.bool, device=self.device)
        self._live_slots[self._rescue_slots] = False

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._typical_gap = self.gap.median().clamp_min(1e-6) if self.gap is not None else None
        self._best_terminal_error = None
        self._terminal_flat = 0
        self._rescue_reference = None
        self._rescue_until = 0
        self._cooldown_until = 0
        self.rescues_started = 0

    def goal_index(self, latent):
        active = super().goal_index(latent)
        if active != len(self.goals) - 1 or not self.rescue_candidates or not self.max_rescues:
            return active
        error = (latent - self.goals[active]).square().sum()
        threshold = self.progress_fraction * self._typical_gap
        if self._best_terminal_error is None or bool(self._best_terminal_error - error >= threshold):
            self._best_terminal_error = error
            self._terminal_flat = 0
        else:
            self._terminal_flat += 1
        return active

    def _choose_reference(self, latent):
        final = len(self.goals) - 1
        first = max(0, final - self.reference_window)
        start = self.goals[first:final - 1]
        next_frame = self.goals[first + 1:final]
        later = self.goals[first + 2:final + 1]
        early_change = next_frame - start
        late_change = later - start
        direction = .5 * (early_change + late_change)
        deficit = self.goals[-1] - latent
        alignment = (direction @ deficit) / (direction.norm(dim=-1) * deficit.norm()).clamp_min(1e-6)
        agreement = (early_change * late_change).sum(dim=-1)
        agreement = agreement / (early_change.norm(dim=-1) * late_change.norm(dim=-1)).clamp_min(1e-6)
        proximity = ((start - latent).square().sum(dim=-1) / self._typical_gap).clamp_max(4.)
        priority = alignment * (.60 + .40 * agreement.clamp(0., 1.)) - .12 * proximity
        small = direction.square().sum(dim=-1) < .02 * self._typical_gap
        priority = torch.where(small, -.5 - .12 * proximity, priority)
        return first + int(priority.argmax())

    def _update_rescue(self, latent):
        if self._rescue_reference is not None and self._goal_age >= self._rescue_until:
            self._rescue_reference = None
            self._cooldown_until = self._goal_age + self.cooldown_blocks
        if (self._rescue_reference is None and self.rescues_started < self.max_rescues
                and self._goal_age >= max(self.terminal_age, self._cooldown_until)
                and self._terminal_flat >= self.stall_blocks and len(self.goals) >= 3):
            self._rescue_reference = self._choose_reference(latent)
            self._rescue_until = self._goal_age + self.rescue_blocks
            self.rescues_started += 1

    def _path_cost(self, prediction, goal):
        normal = super()._path_cost(prediction, goal)
        if self._rescue_reference is None or not self.phase_weight or prediction.shape[1] < 2:
            return normal

        path = prediction.float()
        actual = self.frames[-1]
        final_distance = (path - goal).square().sum(dim=-1)
        sustained_final = torch.maximum(final_distance[:, :-1], final_distance[:, 1:])
        final_start = (actual - goal).square().sum()
        best_live_final = sustained_final.masked_fill(~self._live_slots[:, None], torch.inf).amin()
        final_gain = final_start - best_live_final
        enough_progress = final_gain >= self.forecast_guard * final_start.maximum(self._typical_gap)

        target = self.goals[self._rescue_reference + 1]
        phase_start = (actual - target).square().sum()
        phase_distance = (path - target).square().sum(dim=-1)
        sustained_phase = torch.maximum(phase_distance[:, :-1], phase_distance[:, 1:]).amin(dim=-1)
        phase_gain = (phase_start - sustained_phase) / phase_start.maximum(self._typical_gap)
        scale = self._typical_gap.maximum(.25 * final_start)
        rescue = normal - self.phase_weight * scale * phase_gain.clamp(0., 1.)
        return torch.where(enough_progress, normal, rescue)

    def _search(self, context, goal, history, past):
        if self.index == len(self.goals) - 1 and self.rescue_candidates:
            self._update_rescue(history[-1])
        if self._rescue_reference is None:
            return super()._search(context, goal, history, past)

        # Keep the noise draws, including their pair order, identical to the
        # ordinary sampler. Change only the reserved pairs' observation context.
        blocks = self._noise(self.candidates)
        contexts = context[None].expand(self.candidates, -1, -1).clone()
        reference = (self.goals[self._rescue_reference] - self.z_mean) / self.z_std
        contexts[self._rescue_slots, -1] = torch.lerp(context[-1], reference, self.reference_weight)
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule:
                velocity = self.policy(contexts, blocks, time.expand(self.candidates, -1)).float()
                blocks = blocks + delta[None, :, None] * velocity
        return blocks, self._score(blocks, goal, history, past)
