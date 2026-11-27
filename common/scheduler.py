"""Fourier upstream scheduler formula, stepped per update (documented interval fix)."""
import math
import torch


def make_scheduler(optimizer, max_steps):
    warmup = max(1, int(.01 * max_steps))

    def multiplier(step):
        if step < warmup:
            return step / warmup
        return (1 + math.cos(math.pi * (step - warmup) / (max_steps - warmup))) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
