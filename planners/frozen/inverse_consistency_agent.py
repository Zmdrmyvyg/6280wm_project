"""Prefer imagined transitions whose actions the frozen inverse head can recover."""

import torch

from planners.frozen.timed_goal_agent import TimedGoalPlanningAgent


class InverseConsistencyPlanningAgent(TimedGoalPlanningAgent):
    """Regularize the latent path cost with a frozen-model consistency term.

    The released SMWM learns both forward prediction and the action between two
    nearby embeddings. A path that looks close to the goal but whose predicted
    states imply a different action receives a penalty. The comparison focuses
    on the first few blocks because those are closest to execution and feedback.
    """

    def __init__(self, policy_path, device='cuda', consistency_blocks=4, consistency_weight=.10, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        if not 1 <= consistency_blocks <= self.generate or not 0 <= consistency_weight <= 1:
            raise ValueError('invalid consistency window or weight')
        if not hasattr(self.encoder, 'inverse'):
            raise ValueError('consistency requires the released SMWM architecture')
        self.consistency_blocks = consistency_blocks
        self.consistency_weight = consistency_weight

    def _score(self, blocks, goal, history, past):
        if not self.consistency_weight:
            return super()._score(blocks, goal, history, past)
        count = len(blocks)
        raw = (blocks * self._action_std + self._action_mean).clamp(-1., 1.)
        actions = (raw - self._action_mean) / self._action_std
        full = torch.cat((past[None].expand(count, -1, -1), actions), 1) if past is not None else actions
        with self._autocast():
            predicted = self.encoder.rollout(history[None].expand(count, -1, -1),
                                             self.encoder.action_encoder(full), self.generate)
        horizon = self.consistency_blocks
        first = history[-1:].expand(count, 1, -1)
        before = torch.cat((first, predicted[:, :horizon - 1].float()), 1)
        transitions = torch.cat((before, predicted[:, :horizon].float()), -1)
        inferred = self.encoder.inverse(transitions)
        mismatch = (inferred - actions[:, :horizon]).square().mean(dim=(-1, -2))
        normal = self._path_cost(predicted, goal)
        current_error = (history[-1] - goal).square().sum()
        scale = torch.maximum(current_error, self.gap[self.index]).clamp_min(1e-6)
        return normal + self.consistency_weight * scale * mismatch
