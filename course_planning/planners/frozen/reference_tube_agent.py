"""Score ordered progress along intervals between supplied latent references."""

import numpy as np
import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class ReferenceTubePlanningAgent(TimedGoalPlanningAgent):
    """Prefer trajectories with supported progress between real waypoints.

    Projections onto adjacent reference segments only shape ranking. The
    observed waypoint schedule and the real-context frozen policy batch stay
    unchanged. A plan earns next-segment credit after its own earlier states
    confirm the active waypoint.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, initial_candidates=None,
                 progress_weight=.20, lookahead_weight=.15, tube_radius=.75,
                 duplicate_fraction=.02, temperature=.35, execute=2, policy_amp=True, **kwargs):
        if initial_candidates is not None and initial_candidates != candidates:
            raise ValueError('reference tube planning uses one shared candidate batch')
        if (not 0. <= progress_weight <= .5 or not 0. <= lookahead_weight <= .5
                or progress_weight + lookahead_weight > .5):
            raise ValueError('reference tube score weights must be nonnegative and sum to at most .5')
        if not 0. < tube_radius <= 4. or not 0. < duplicate_fraction <= 1.:
            raise ValueError('invalid tube radius or near-duplicate threshold')
        self.progress_weight = progress_weight
        self.lookahead_weight = lookahead_weight
        self.tube_radius = tube_radius
        self.duplicate_fraction = duplicate_fraction
        super().__init__(policy_path, device, candidates=candidates, initial_candidates=candidates,
                         temperature=temperature, execute=execute, policy_amp=policy_amp, **kwargs)

    @torch.no_grad()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._segment_starts = None
        if self.goals is None or not (self.progress_weight or self.lookahead_weight):
            return
        initial = self._encode(np.asarray(init_frame)[None])
        self._segment_starts = torch.cat((initial, self.goals[:-1]), dim=0)
        self._segment_vectors = self.goals - self._segment_starts
        self._segment_lengths = self._segment_vectors.square().sum(dim=-1)
        typical = self._segment_lengths.median().clamp_min(1e-6)
        self._segment_scales = self._segment_lengths.clamp_min(.25 * typical)
        self._segment_valid = self._segment_lengths >= self.duplicate_fraction * typical

    def _tube_coordinates(self, latents, window):
        vectors = self._segment_vectors[window]
        delta = latents.unsqueeze(-2) - self._segment_starts[window]
        dot = (delta * vectors).sum(dim=-1)
        progress = (dot / self._segment_lengths[window].clamp_min(1e-8)).clamp(0., 1.)
        residual = (delta - progress.unsqueeze(-1) * vectors).square().sum(dim=-1)
        support = (1. - residual / (self.tube_radius * self._segment_scales[window])).clamp(0., 1.)
        return progress, support * self._segment_valid[window]

    def _path_cost(self, prediction, goal):
        base = super()._path_cost(prediction, goal)
        horizon = prediction.shape[1]
        if self._segment_starts is None or horizon < 2:
            return base

        index = self.index
        can_look_ahead = self.lookahead_weight and index + 1 < len(self.goals) and horizon > 2
        window = slice(index, index + (2 if can_look_ahead else 1))
        path = prediction.float()
        progress, support = self._tube_coordinates(path, window)
        live_progress, live_support = self._tube_coordinates(self.frames[-1].float(), slice(index, index + 1))
        start = live_progress[0] * live_support[0]
        gain = (progress[:, :, 0] - start).clamp_min(0.) * support[:, :, 0]
        persistent_gain = torch.minimum(gain[:, :-1], gain[:, 1:]).amax(dim=-1)
        bonus = self.progress_weight * persistent_gain

        if can_look_ahead:
            distance = (path - goal).square().sum(dim=-1)
            arrival = distance <= self.tau * self._segment_lengths[index]
            confirmed = arrival[:, :-1] & arrival[:, 1:]
            # For frame t, require the two-frame arrival to end before t.
            earlier_arrival = confirmed[:, :-1].cumsum(dim=-1) > 0
            following = (progress[:, 2:, 1] * support[:, 2:, 1] * earlier_arrival).amax(dim=-1)
            bonus = bonus + self.lookahead_weight * following * self._segment_valid[index]

        return base - self._segment_scales[index] * bonus
