"""Policy-anchored planning. No simulator state is available to this controller."""
import json
from pathlib import Path
import numpy as np
import torch
from policy.base_agent import LatentPolicyAgent as MatchedPolicyAgent
from world_model.model import load_fourier
from world_model.count_readout import load as load_count
from planner.wrist_math import terminal_wrist_jacobian as terminal_jacobian
from planner.wrist_math import wrist_feedback as block_feedback

VARIANTS = ('cem', 'sqp', 'sqp_tvlqr')
from common.config import load_config
CFG=load_config('planner')
RADIUS=CFG['radius_std']
PENALTY=CFG['residual_penalty']
BUDGET_M=CFG['cumulative_wrist_command_budget_m']
COUNT_WEIGHT=CFG['count_weight']
IMAGE_WEIGHT=CFG['image_weight']



class Agent(MatchedPolicyAgent):
    def __init__(self, run, variant):
        self.run = Path(run)
        self.variant = variant
        snap = self.run/'checkpoints'
        super().__init__(snap/'policy.pt', world_model=snap/'encoder.pt',
                         generate=16, execute=1, n_steps=10, lag=0)
        self.fm, _ = load_fourier(snap/'wm.pt')
        self.count_head, count_info = load_count(snap/'count.pt')
        torch.testing.assert_close(count_info['z_mean'].to(self.device),self.fm.z_mean,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(count_info['z_std'].to(self.device),self.fm.z_std,atol=1e-6,rtol=1e-6)
        for key in ('z_mean', 'z_std'):
            torch.testing.assert_close(getattr(self.fm, key), torch.tensor(self.info[key], device=self.device), atol=1e-6, rtol=1e-6)
        self.goal_cache = torch.load(self.run/'checkpoints/goal_latents.pt', map_location='cpu', weights_only=False)
        self.extra_generator = torch.Generator(device=self.device)
        self.search_generator = torch.Generator(device=self.device)
        self.diag_path = None
        self.reset()

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        # MatchedPolicyAgent.__init__ dispatches here before fm/cache exist.
        super().reset(seed)
        self.index = self.observation = self.interventions = 0
        self.previous_prediction = self.feedback = self.previous_plan = None
        self.previous_goal = self.previous_goal_distance = self.predicted_progress = None
        self.goals = None
        self.wrist_offset = torch.zeros(3, device=self.device)
        self.selected_count_hat = self.anchor_count_hat = None
        if hasattr(self, 'extra_generator'):
            self.extra_generator.manual_seed((int(seed or 0)+31013) % (2**63-1))
            self.search_generator.manual_seed((int(seed or 0)+71933) % (2**63-1))
        if goal_frames is not None:
            self.goals = self.goal_cache['scenes'][int(self.scene_seed)]['goals'].to(self.device)
            assert len(self.goals) == len(goal_frames)

    @torch.no_grad()
    def anchor(self, frame):
        """Exactly the original policy's batch1 sampling and RNG stream."""
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        z = (z-self.z_mean)/self.z_std
        self.history = (self.history+[z])[-self.policy.cfg.context:]
        ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
        context = torch.stack(ctx)[None]
        blocks = self.policy.sample(context, 16, 10, 0, self.generator)[0]
        # Preserve the baseline CPU/NumPy affine conversion, then return to GPU.
        raw = np.clip(blocks.cpu().numpy()*self.a_std+self.a_mean, -1, 1)
        # Use the original controller's first-block CPU affine conversion.
        raw[:1] = np.clip(blocks[:1].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
        return z, context, torch.from_numpy(raw.reshape(16, 5, 25)).to(self.device)

    def decode_residual(self, anchor, residual):
        plans = anchor[None].expand(len(residual), -1, -1, -1).clone()
        plans[:, 0, :, :3] = (plans[:, 0, :, :3]+residual.reshape(-1, 5, 3)*self.fm.a_std[:3].clamp_min(.01)).clamp(-1, 1)
        return plans

    def project(self, residual, anchor):
        """Keep every executed prefix within the episode's cumulative XYZ budget."""
        r = residual.reshape(-1,5,3).clone()
        scale = self.fm.a_std[:3].clamp_min(.01)
        total = self.wrist_offset[None].expand(len(r),-1).clone()
        for t in range(5):
            lower = torch.maximum((-BUDGET_M-total)/(CFG['native_wrist_command_scale_m']*scale),(-1-anchor[0,t,:3])/scale).clamp_min(-RADIUS)
            upper = torch.minimum((BUDGET_M-total)/(CFG['native_wrist_command_scale_m']*scale),(1-anchor[0,t,:3])/scale).clamp_max(RADIUS)
            assert bool((lower <= upper+1e-6).all()), 'Empty wrist budget constraint'
            r[:,t] = torch.maximum(lower,torch.minimum(upper,r[:,t]))
            total += r[:,t]*scale*CFG['native_wrist_command_scale_m']
        return r.flatten(1)

    @torch.no_grad()
    def losses(self, z, goal, anchor, residual):
        plans = self.decode_residual(anchor, residual)
        end = self.fm.terminal(z.expand(len(plans), -1), plans.flatten(1, 2))
        self.last_candidate_counts = self.count_head.expected_count(end)
        return -COUNT_WEIGHT*self.last_candidate_counts+IMAGE_WEIGHT*(end-goal).square().mean(-1)+PENALTY*residual.square().sum(-1)/CFG['residual_normalizer']

    @torch.no_grad()
    def quadratic(self,z,goal,anchor,residual):
        plan=self.decode_residual(anchor,residual[None])[0]
        end,jac=terminal_jacobian(self.fm.dynamics,z,self.fm.controls(plan.flatten(0,1)))
        with torch.enable_grad():
            point=end.detach().requires_grad_(True)
            count_gradient=torch.autograd.grad(self.count_head.expected_count(point),point)[0].detach()
        grad=2*IMAGE_WEIGHT*jac.T@(end-goal)/z.numel()-COUNT_WEIGHT*jac.T@count_gradient+2*PENALTY*residual/CFG['residual_normalizer']
        normal=2*IMAGE_WEIGHT*jac.T@jac/z.numel()+(2*PENALTY/CFG['residual_normalizer']+CFG['sqp']['damping'])*torch.eye(15,device=self.device)
        return end,jac,grad,normal

    @torch.no_grad()
    def refine(self, z, goal, anchor):
        zero = torch.zeros(15, device=self.device)
        best = zero.clone()
        if self.variant == 'cem':
            mean, std = zero.clone(), torch.full_like(zero, CFG['cem']['initial_std'])
            for _ in range(CFG['iterations']):
                samples = (mean+torch.randn(CFG['cem']['samples'], 15, device=self.device, generator=self.search_generator)*std).clamp(-RADIUS, RADIUS)
                samples[0] = zero; samples[1] = best
                samples = self.project(samples,anchor)
                losses = self.losses(z, goal, anchor, samples)
                elite = samples[losses.topk(CFG['cem']['elites'], largest=False).indices]
                best = samples[losses.argmin()].clone()
                mean = elite.mean(0); std = elite.std(0).clamp_min(CFG['cem']['minimum_std'])
        else:
            for _ in range(CFG['iterations']):
                end, jac, grad, normal = self.quadratic(z,goal,anchor,best)
                assert jac.shape == (z.numel(), 15)
                direction = torch.linalg.solve(normal, grad)
                samples = torch.stack([(best-a*direction).clamp(-RADIUS, RADIUS) for a in CFG['sqp']['line_search']]+[zero])
                samples = self.project(samples,anchor)
                best = samples[self.losses(z, goal, anchor, samples).argmin()].clone()
            if self.variant == 'sqp_tvlqr' and self.feedback is not None and len(self.feedback[1]) > 1:
                states, gains, normalized = self.feedback
                # Feedback uses the previous forecast at the newly observed boundary.
                correction = gains[1]@(z-states[1])
                corrected = normalized[1, :, :3].flatten()-correction
                feedback_native = corrected.reshape(5, 3)*self.fm.a_std[:3]+self.fm.a_mean[:3]
                candidate = ((feedback_native-anchor[0, :, :3])/self.fm.a_std[:3].clamp_min(.01)).flatten().clamp(-RADIUS, RADIUS)
                samples = torch.stack([zero, best, candidate])
                samples = self.project(samples,anchor)
                best = samples[self.losses(z, goal, anchor, samples).argmin()].clone()
        # The unchanged policy is always feasible under the SAME penalized cost.
        candidates = torch.stack([zero, best])
        scores = self.losses(z, goal, anchor, candidates)
        if not torch.isfinite(scores).all():
            return anchor, zero
        index=int(scores.argmin())
        self.selected_count_hat=float(self.last_candidate_counts[index])
        self.anchor_count_hat=float(self.last_candidate_counts[0])
        best = candidates[index]
        return self.decode_residual(anchor, best[None])[0], best

    @torch.no_grad()
    def step(self, frame):
        z, context, anchor = self.anchor(frame)
        self.index = min(self.observation//16, len(self.goals)-1) if self.goals is not None else 0
        goal = self.goals[self.index] if self.goals is not None else z
        horizon = max(1, min(16, (self.index+1)*16-self.observation))
        self.last_horizon_blocks = horizon
        chosen, selected = anchor[:horizon], 0
        residual = torch.zeros(15, device=self.device)
        if self.variant.startswith('rank'):
            extra = self.policy.sample(context.expand(15, -1, -1), 16, 10, 0, self.extra_generator)
            mean = torch.as_tensor(self.a_mean, device=self.device);std = torch.as_tensor(self.a_std, device=self.device)
            proposals = torch.cat([anchor[None], (extra*std+mean).clamp(-1, 1).reshape(15, 16, 5, 25)])[:, :horizon]
            end = self.fm.terminal(z.expand(16, -1), proposals.flatten(1, 2))
            scores = (end-goal).square().mean(-1)
            if torch.isfinite(scores).all():
                selected = int(scores.argmin());chosen = proposals[selected]
        elif self.variant in VARIANTS:
            chosen, residual = self.refine(z, goal, anchor[:horizon])
        elif self.variant != 'anchor':
            raise ValueError(self.variant)
        prediction_error = None if self.previous_prediction is None else float((z-self.previous_prediction).square().mean())
        actual_progress = None if self.previous_goal is None else self.previous_goal_distance-float((z-self.previous_goal).square().mean())
        previous_predicted_progress = self.predicted_progress
        self.previous_prediction = self.fm.terminal(z, chosen[0])
        self.previous_goal_distance = float((z-goal).square().mean())
        self.predicted_progress = self.previous_goal_distance-float((self.previous_prediction-goal).square().mean())
        self.previous_goal = goal.clone()
        if self.variant == 'sqp_tvlqr':self.feedback = block_feedback(self.fm, z, chosen)
        changed = bool((chosen[0]-anchor[0]).abs().max()>1e-7)
        prefixes = self.wrist_offset[None]+((chosen[0,:,:3]-anchor[0,:,:3])*CFG['native_wrist_command_scale_m']).cumsum(0)
        assert float(prefixes.abs().max()) <= BUDGET_M+1e-7, 'Cumulative wrist command budget exceeded'
        self.wrist_offset = prefixes[-1].clone().clamp(-BUDGET_M,BUDGET_M)
        self.interventions += changed
        if self.diag_path is not None:
            row = dict(observation=self.observation, goal_index=self.index, selected=selected,
                planning_horizon_s=horizon*.5, planned_endpoint_s=(self.observation+horizon)*.5, goal_deadline_s=(self.index+1)*8,
                intervened=changed, correction_rms=float(residual.square().mean().sqrt()),
                correction_max=float(residual.abs().max()), prediction_mse_0_5s=prediction_error,
                cumulative_wrist_offset_m=self.wrist_offset.cpu().tolist(),prefix_wrist_offset_max_m=float(prefixes.abs().max()),
                observed_count_estimate=float(self.count_head.expected_count(z)),
                predicted_terminal_count=self.selected_count_hat,policy_terminal_count=self.anchor_count_hat,
                previous_predicted_goal_progress=previous_predicted_progress,
                previous_actual_goal_progress=actual_progress)
            with self.diag_path.open('a') as f:f.write(json.dumps(row)+'\n')
        self.observation += 1
        return chosen[0].cpu().numpy().astype(np.float32)
