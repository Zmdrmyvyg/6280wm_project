"""FP32 CUDA graph for the frozen, lag-zero Antithetic policy sampler."""
import torch
import torch.nn.functional as F

from common.torch_utils import modulate
from policy.backbone import timestep_embedding


def _forward_modulated(block, tokens, modulation, mask):
    """Run policy.backbone.Block.forward with its AdaLN tensor already computed."""
    s1, g1, a1, s2, g2, a2 = modulation.chunk(6, -1)
    b, n, d = tokens.shape
    h = modulate(block.norm1(tokens), s1, g1)
    q, k, v = block.qkv(h).view(b, n, 3, block.heads, d // block.heads).permute(2, 0, 3, 1, 4)
    attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    tokens = tokens + a1 * block.proj(attention.transpose(1, 2).reshape(b, n, d))
    return tokens + a2 * block.mlp(modulate(block.norm2(tokens), s2, g2))


class CachedEulerDecoder:
    """Cache the ten time-dependent modulations. Refresh context and noise on every replay."""

    @torch.no_grad()
    def __init__(self, model, schedule, batch=32):
        if not model.pos.is_cuda or model.pos.dtype != torch.float32:
            raise ValueError('The cached sampler requires an FP32 policy on CUDA')
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('The cached sampler requires a frozen policy in evaluation mode')

        cfg = model.cfg
        self.context = model.pos.new_zeros((1, cfg.context, cfg.latent_dim))
        self.noise = model.pos.new_zeros((batch, cfg.horizon, cfg.action_dim))
        self.steps = []
        # Preserve the original batch shapes and arithmetic during precomputation.
        for start, end in schedule:
            time = start.expand(batch, cfg.horizon)
            embedded = model.t_embed(timestep_embedding(time, 256))
            cond = torch.cat((model.obs_cond.expand(batch, cfg.context, -1), embedded), dim=1)
            layers = tuple(block.ada(cond) for block in model.blocks)
            output = model.out_ada(cond[:, cfg.context:])
            self.steps.append((end - start, layers, output))

        stream = torch.cuda.Stream(device=model.pos.device)
        current = torch.cuda.current_stream(model.pos.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._decode(model)
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._decode(model)

    def _decode(self, model):
        actions = self.noise
        observations = model.obs_in(self.context.expand(len(actions), -1, -1))
        for delta, layers, output in self.steps:
            tokens = torch.cat((observations, model.act_in(actions)), dim=1) + model.pos
            for block, modulation in zip(model.blocks, layers, strict=True):
                tokens = _forward_modulated(block, tokens, modulation, model.mask)
            shift, scale = output.chunk(2, dim=-1)
            features = model.norm(tokens[:, model.cfg.context:])
            velocity = model.out(modulate(features, shift, scale)).float()
            actions = actions + delta * velocity
        return actions

    def __call__(self, context, noise):
        if context.shape != self.context.shape or noise.shape != self.noise.shape:
            raise ValueError('Unexpected context or action shape for cached Antithetic')
        self.context.copy_(context)
        self.noise.copy_(noise)
        self.graph.replay()
        return self.output
