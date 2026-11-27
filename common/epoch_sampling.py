"""Resumable global shuffled epochs, partitioned into disjoint DDP rank batches."""
import numpy as np


class EpochSampler:
    def __init__(self, windows, global_batch=128, world=8, seed=42):
        if windows < global_batch or global_batch % world:
            raise ValueError('Require a complete global batch divisible across ranks')
        self.windows = windows
        self.batch = global_batch
        self.local_batch = global_batch // world
        self.world = world
        self.seed = seed
        self.steps_per_epoch = windows // global_batch
        self.epoch = None

    def indices(self, step, rank):
        if step < 1 or not 0 <= rank < self.world:
            raise ValueError('One-based update and valid DDP rank required')
        epoch, batch = divmod(step - 1, self.steps_per_epoch)
        if epoch != self.epoch:
            self.order = np.random.default_rng(self.seed + epoch).permutation(self.windows)
            self.epoch = epoch
        start = batch*self.batch + rank*self.local_batch
        return self.order[start:start+self.local_batch]
