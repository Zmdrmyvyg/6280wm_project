# Exact historical exploration acquisition source
These five files are the unchanged acquisition/packing implementation that generated
the selected WM's data. They preserve the source's strict workspace/source manifests.
They are intentionally distinct from the portable inference and replay trainer.
Run them in the original cluster layout (STACK_ROOT), using the prerequisite
plain FM90k, original Fourier490k, count head, recorded MuJoCo states and ensemble.
See configs/exploration.yaml and docs/TRAINING.md for inputs and outputs.
Do not substitute the new goal-conditioned policy when reproducing these branches:
the acquisition used the older plain FM policy. This repository includes the
selected final checkpoint, not every historical initialization or the dataset.
