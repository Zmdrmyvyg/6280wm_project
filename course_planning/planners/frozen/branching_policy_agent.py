"""Branch from policy prefixes using the frozen world's predicted observations."""

from contextlib import nullcontext

import torch

from planners.frozen.elite_noise_agent import EliteNoisePlanningAgent


class BranchingPolicyPlanningAgent(EliteNoisePlanningAgent):
    """Compare fresh plans and policy suffixes sampled from imagined states.

    The initial search predicts full trajectories from real observations.
    Selected prefixes are held fixed as the policy samples new suffixes
    conditioned on their predicted observations. Each complete branch is
    scored on the same horizon, reusing the identical world-model prefix.
    """

    def __init__(self, policy_path, device='cuda', candidates=32, branch_candidates=8,
                 branch_blocks=None, branch_parents=4, prefix_weight=.60,
                 temperature=.35, branch_temperature=None, execute=2, policy_amp=True,
                 **kwargs):
        if not isinstance(candidates, int) or not 1 <= candidates <= 32:
            raise ValueError('candidates must be an integer from 1 to 32')
        if not isinstance(branch_candidates, int) or not 0 <= branch_candidates < candidates:
            raise ValueError('branch_candidates must leave at least one fresh candidate')
        if not isinstance(branch_parents, int) or branch_parents < 1:
            raise ValueError('branch_parents must be a positive integer')
        if not 0. <= prefix_weight <= 1.:
            raise ValueError('prefix_weight must be between zero and one')
        if branch_temperature is None:
            branch_temperature = temperature
        if not 0. <= branch_temperature <= 1.:
            raise ValueError('branch_temperature must be between zero and one')
        super().__init__(policy_path, device, candidates=candidates,
                         initial_candidates=candidates - branch_candidates,
                         temperature=temperature, execute=execute, policy_amp=policy_amp, **kwargs)
        if branch_blocks is None:
            branch_blocks = max(execute, min(3, self.generate - 1))
        if branch_candidates and (not isinstance(branch_blocks, int)
                                  or not execute <= branch_blocks < self.generate):
            raise ValueError('branch_blocks must preserve all executed blocks and leave a suffix')
        self.branch_candidates = branch_candidates
        self.branch_blocks = branch_blocks
        self.branch_parents = min(branch_parents, self.initial_candidates, branch_candidates)
        self.prefix_weight = prefix_weight
        self.branch_temperature = branch_temperature

    def _sample_suffix(self, context):
        count = self.branch_candidates
        length = self.generate - self.branch_blocks
        shape = (count, length, self.policy.cfg.action_dim)
        blocks = torch.randn(shape, device=self.device, generator=self.generator) * self.branch_temperature
        updates = self.n_steps + (length - 1) * min(self.n_steps, self.lag)
        with self._autocast() if self.policy_amp else nullcontext():
            for time, delta in self._sampler_schedule[:updates]:
                velocity = self.policy(context, blocks, time[:length].expand(count, -1)).float()
                blocks = blocks + delta[None, :length, None] * velocity
        return blocks

    def _clip_for_prediction(self, blocks):
        raw = (blocks * self._action_std + self._action_mean).clamp(-1., 1.)
        return (raw - self._action_mean) / self._action_std

    def _branch(self, fresh, context, goal, history, embedded, prediction, costs):
        count = self.branch_candidates
        split = self.branch_blocks
        split_costs = (prediction[:, split - 1].float() - goal).square().sum(dim=-1)
        parents = torch.lerp(costs, split_costs, self.prefix_weight)
        elite = parents.topk(self.branch_parents, largest=False, sorted=True).indices
        selected = elite[torch.arange(count, device=self.device) % self.branch_parents]
        prefix = prediction[selected, :split]

        normalized = (prefix.float() - self.z_mean) / self.z_std
        policy_context = torch.cat((context[None].expand(count, -1, -1), normalized), dim=1)
        suffix = self._sample_suffix(policy_context[:, -self.policy.cfg.context:])

        # Prefix frames were all predicted using the original real context.
        future_history = torch.cat((history[None].expand(count, -1, -1), prefix), dim=1)
        future_history = future_history[:, -self.encoder.cfg.context:]
        stop = len(history) - 1 + split
        start = stop - future_history.shape[1] + 1
        previous = embedded[selected, start:stop]
        with self._autocast():
            new_acts = self.encoder.action_encoder(self._clip_for_prediction(suffix))
            actions = torch.cat((previous, new_acts), dim=1)
            new_latents = self.encoder.rollout(future_history, actions, self.generate - split)
        whole_path = torch.cat((prefix, new_latents), dim=1)
        branch = torch.cat((fresh[selected, :split], suffix), dim=1)
        return branch, self._path_cost(whole_path, goal)

    def _search(self, context, goal, history, past):
        count = self.initial_candidates
        fresh = self._decode(self._noise(count), context)
        acts = self._clip_for_prediction(fresh)
        if past is not None:
            acts = torch.cat((past[None].expand(count, -1, -1), acts), dim=1)
        with self._autocast():
            embedded = self.encoder.action_encoder(acts)
            prediction = self.encoder.rollout(history[None].expand(count, -1, -1),
                                              embedded, self.generate)
        costs = self._path_cost(prediction, goal)
        if not self.branch_candidates:
            return fresh, costs
        branches, branch_costs = self._branch(fresh, context, goal, history, embedded, prediction, costs)
        return torch.cat((fresh, branches), dim=0), torch.cat((costs, branch_costs), dim=0)
