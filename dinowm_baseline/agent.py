"""Goal-conditioned planner that ranks the policy's candidate chunks with a DINO-WM."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import IMAGENET_MEAN, IMAGENET_STD, RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent
from dinowm_baseline.frames import to_square


class DinoWMPlanningAgent(GoalPlanningAgent):
    """GoalPlanningAgent with the candidate rollouts and goal distance moved to a DINO-WM.

    The frozen course encoder still feeds the policy and the subgoal switching rule, and the
    policy sampler draws the same candidates as in the course baseline. The only difference is
    the world model that ranks them: each candidate is rolled out in DINO patch space and scored
    by the mean squared distance between its final predicted patch embedding and the active
    subgoal's.

    dino_ckpt is a stable-worldmodel checkpoint (weights .pt with config.json beside it) and
    dataset_meta the .json written by dinowm_baseline.convert for the training file. Both
    default to the DINOWM_CKPT / DINOWM_DATASET_META environment variables.
    """

    def __init__(self, policy_path, device='cuda', dino_ckpt=None, dataset_meta=None, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        from stable_worldmodel.wm.utils import load_pretrained
        meta = json.loads(Path(dataset_meta or os.environ['DINOWM_DATASET_META']).read_text())
        self.dino = load_pretrained(str(dino_ckpt or os.environ['DINOWM_CKPT'])).to(device).eval().requires_grad_(False)
        if list(self.dino.extra_encoders) != ['action']:
            raise ValueError('the planner only sees frames, so the DINO-WM must be trained with '
                             f'wm.encoding={{action: N}} only; got {list(self.dino.extra_encoders)}')
        self.image_size, self.layout = meta['image_size'], meta['layout']
        self.d_mean = torch.tensor(meta['action_mean'], dtype=torch.float32, device=device)
        self.d_std = torch.tensor(meta['action_std'], dtype=torch.float32, device=device).clamp(min=1e-8)
        self.pixel_mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.pixel_std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.dino_frames, self.raw_blocks, self.dino_goals = [], [], None
        if goal_frames is not None:
            self.dino_goals = self._dino_encode(np.asarray(goal_frames))

    @torch.no_grad()
    def _dino_encode(self, frames):
        """(B, 128, 256, 3) uint8 tiled frames -> (B, patches, dim) DINO patch embeddings."""
        x = np.stack([to_square(frame, self.image_size, self.layout) for frame in frames])
        x = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float()/255
        x = (x-self.pixel_mean)/self.pixel_std
        with self._autocast():
            return self.dino._encode_image(x[:, None])[:, 0].float()

    @torch.no_grad()
    def _score(self, raw, goal):
        """raw: (N, H, 125) candidate blocks in raw action units; goal: (patches, dim).

        Returns (N,) distances between each candidate's predicted patch embedding after its
        last block and the goal embedding. Context frame k is paired with the block executed
        after it, the current frame with each candidate's first block, as in training.
        """
        dino, n, horizon = self.dino, raw.size(0), raw.size(1)
        ctx = torch.stack(self.dino_frames)
        c, dim = ctx.size(0), ctx.size(-1)
        acts = (raw-self.d_mean)/self.d_std
        if c > 1:
            past = (torch.stack(self.raw_blocks[len(self.raw_blocks)-c+1:])-self.d_mean)/self.d_std
            acts = torch.cat([past[None].expand(n, -1, -1), acts], 1)

        def join(visual, action):
            tiled = action[:, :, None].expand(-1, -1, visual.size(2), -1)
            return torch.cat([visual, tiled.to(visual.dtype)], -1)

        with self._autocast():
            action = dino.extra_encoders['action'](acts)
            z = join(ctx[None].expand(n, -1, -1, -1), action[:, :c])
            for h in range(horizon):
                pred = dino.predict(z[:, -dino.history_size:])[:, -1:, :, :dim]
                if h < horizon-1:
                    z = torch.cat([z, join(pred, action[:, c+h:c+h+1])], 1)
        return (pred[:, 0].float()-goal).square().mean((1, 2))

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.dino_goals[self.goal_index(z)]
        self.dino_frames = (self.dino_frames+[self._dino_encode(frame[None])[0]])[-self.dino.history_size:]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                        self.lag, self.generator)
            raw = np.clip(blocks.float().cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            best = 0
            if n > 1:
                self.last_distance = self._score(torch.from_numpy(raw).to(self.device), goal)
                best = int(self.last_distance.argmin())
            self.queue = list(raw[best, :self.execute].reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.raw_blocks.append(torch.from_numpy(block.reshape(-1)).to(self.device))
        return block
