"""Run stable-worldmodel's DINO-WM training script, unmodified, with three additions it lacks.

Early stopping: training ends once the epoch validation loss has not dropped by more than
DINOWM_MIN_DELTA (default 0) for DINOWM_PATIENCE epochs (default 5). The epoch with the lowest
validation loss is kept as weights_epoch_best.pt next to the script's own weights_epoch_N.pt.
Warm start: if DINOWM_INIT names a weights .pt, the model starts from it instead of from scratch.
Resuming: the full training state is written to <checkpoints>/<run name>_resume.ckpt every
DINOWM_SAVE_STEPS steps (default 2000) and after each validation; if that file exists, the same
command continues the run from it (optimizer, epoch and early-stopping counters included).

  DINOWM_SCRIPT=<stable-worldmodel>/scripts/train/prejepa.py python -m dinowm_baseline.train [hydra overrides]

The script path comes from the environment so that the command line holds only Hydra overrides:
with several GPUs Lightning re-runs this module with the same arguments for every other GPU.
"""
import importlib.util
import inspect
import os
from pathlib import Path

import lightning as pl
from lightning.pytorch.callbacks import EarlyStopping
from stable_worldmodel.data.utils import get_cache_dir
import torch

MONITOR = 'validate/pixels_loss_epoch'


class BestWeights(pl.Callback):
    """Save the model through the script's own saver whenever the validation loss reaches a new low."""

    def __init__(self, saver):
        self.saver, self.best = saver, float('inf')

    def on_validation_end(self, trainer, module):
        if trainer.sanity_checking or MONITOR not in trainer.callback_metrics:
            return
        score = float(trainer.callback_metrics[MONITOR])
        if score < self.best:
            self.best = score
            if trainer.is_global_zero:
                self.saver._save(module.model, 'best')

    def state_dict(self):
        return {'best': self.best}

    def load_state_dict(self, state):
        self.best = state['best']


class Resume(pl.Callback):
    """Keep one checkpoint of the full training state, replaced atomically."""

    def __init__(self, path, every):
        self.path, self.every = str(path), every

    def save(self, trainer):
        trainer.save_checkpoint(self.path+'.tmp')  # called on every rank: Lightning synchronises them here
        if trainer.is_global_zero:
            os.replace(self.path+'.tmp', self.path)

    def on_train_batch_end(self, trainer, *_):
        if trainer.global_step % self.every == 0:
            self.save(trainer)

    def on_validation_end(self, trainer, module):
        if not trainer.sanity_checking:
            self.save(trainer)


class Trainer(pl.Trainer):
    def __init__(self, *args, callbacks=None, **kwargs):
        env = os.environ.get
        saver = next(c for c in callbacks if hasattr(c, 'run_name'))  # the script's SaveCkptCallback
        stop = EarlyStopping(MONITOR, mode='min', patience=int(env('DINOWM_PATIENCE', 5)),
                             min_delta=float(env('DINOWM_MIN_DELTA', 0)), verbose=True)
        # Plain callbacks rather than ModelCheckpoint: stable-pretraining moves every ModelCheckpoint
        # into a new folder per launch, which a later launch could not find. Order matters: the
        # resume file must hold the counters as updated by the two callbacks before it.
        self.resume = Resume(Path(get_cache_dir(sub_folder='checkpoints'))/f'{saver.run_name}_resume.ckpt',
                             int(env('DINOWM_SAVE_STEPS', 2000)))
        super().__init__(*args, callbacks=[*callbacks, stop, BestWeights(saver), self.resume], **kwargs)

    def fit(self, model, *args, **kwargs):
        if os.path.exists(self.resume.path):
            kwargs['ckpt_path'] = self.resume.path
            if 'weights_only' in inspect.signature(super().fit).parameters:
                kwargs['weights_only'] = False  # our own file; restore everything, not just tensors
            print(f'resuming from {self.resume.path}', flush=True)
        elif os.environ.get('DINOWM_INIT'):
            model.model.load_state_dict(torch.load(os.environ['DINOWM_INIT'], map_location='cpu'))
            print(f'warm start from {os.environ["DINOWM_INIT"]}', flush=True)
        return super().fit(model, *args, **kwargs)


if __name__ == '__main__':
    pl.Trainer = Trainer
    # Executed under the name __main__ so that its `if __name__ == '__main__'` entry point runs
    # and Hydra finds the config folder next to the script.
    spec = importlib.util.spec_from_file_location('__main__', os.environ['DINOWM_SCRIPT'])
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
