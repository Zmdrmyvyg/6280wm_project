# DINO-WM baseline

A DINO-WM world model that drops into this pipeline in place of the Fourier model: the policy,
count head and CEM planner stay as they are. Everything is in this folder; nothing else in the
repository is changed.

| File | What it is |
|---|---|
| `checkpoints/dinowm_cls.pt` | DINO-WM predictor on the 768-D latents (stable-worldmodel's `CausalPredictor`, 6 layers, 3 history frames, 19.4 M parameters). Trained on the course demonstrations only (train split of `jepa-cache-4cube-20k`, your `latents.f16`), z-scored with the statistics in `policy.pt`. Epoch 15, validation loss 0.1749. |
| `checkpoints/base_fm_policy.pt.part-*` | Plain flow-matching policy: `policy.train_base` with the `base_training` defaults on the same latents. Stopped early at step 100,000; EMA weights of step 90,000, validation loss 0.2405. In two parts because of GitHub's 100 MB file limit. |
| `train_cls.py`, `pipeline_agent.py`, `evaluate_pipeline.py`, `encode_cls.py` | Model and training, agents, benchmark runner, encoder with public weights. |

## Run

From the repository root:

```bash
pip install "stable-worldmodel @ git+https://github.com/galilai-group/stable-worldmodel@21446f1" transformers
cat dinowm_baseline/checkpoints/base_fm_policy.pt.part-* > dinowm_baseline/checkpoints/base_fm_policy.pt

PYTHONPATH=third_party/course python -m dinowm_baseline.evaluate_pipeline --planner cem \
    --world-model dinowm_baseline/checkpoints/dinowm_cls.pt --pipeline . \
    --goals checkpoints/goals.npz --out runs/eval_dinowm --shards N --shard-index i
```

It mirrors `scripts/evaluate.py`: the same 900 episodes, one JSON per episode, `summary.json`
at the end, resumable. `--planner` is one of

- `cem`: your CEM on DINO-WM, proposals from `checkpoints/policy.pt`
- `policy_only`: `checkpoints/policy.pt` alone, through the same code
- `base_policy`, `base_cem`: the same two with
  `--policy dinowm_baseline/checkpoints/base_fm_policy.pt` instead

`sqp` and `sqp_tvlqr` are not available: they need the Fourier model's closed-form derivatives.

Of this repository's assets only `checkpoints/policy.pt`, `count.pt` and `goals.npz` are read.
Three things differ from `scripts/evaluate.py`, because we do not have `encoder.pt`,
`goal_latents.pt` or `wm.pt`:

- **Encoder**: your `FrozenDinoMultiImageFeatures` with the public `facebook/dinov2-small`
  weights (fetched from Hugging Face on first use). On 551,654 frames its latents match your
  cache: lowest cosine 0.999995.
- **Goal latents**: the goal frames are encoded when an episode starts.
- **World model**: `pipeline_agent.DinoWM`. Unlike the Fourier model it conditions on the two
  previous frames, so the agent calls `fm.reset()` per episode and `fm.record(z, action)` after
  every step. To use it inside your own controller, set `agent.fm = DinoWM(path)` and add those
  two calls (see `PlannerAgent`).

Tested with the course repository at 9540172, this repository at 3b49a47, Python 3.11,
torch 2.15, transformers 5.24.1, stable-worldmodel 0.1.1.

## Our results

900 episodes (300 scenes x policy seeds 0, 2, 3), rendered with EGL.

| Policy | Planner | World model | Mean peak boxes | >=1 | >=2 | >=3 | 4 | Success |
|---|---|---|---|---|---|---|---|---|
| `base_fm_policy.pt` | None | - | 1.849 | 87.4% | 60.2% | 28.8% | 8.4% | 5.7% |
| `base_fm_policy.pt` | CEM | `dinowm_cls.pt` | 1.917 | 89.0% | 63.0% | 29.9% | 9.8% | 4.7% |
| `policy.pt` | None | - | 2.422 | 96.6% | 81.9% | 48.0% | 15.8% | 8.2% |
| `policy.pt` | CEM | `dinowm_cls.pt` | 2.508 | 96.9% | 83.9% | 51.7% | 18.3% | 12.4% |

SHA-256:

```
d2713ff717e16ae3a1b9fb368acb4b22ffbf5c21a79c357c7d4c762e7d43d817  dinowm_cls.pt
a6b0b4c63b92aa2b18d7acbad20fcaa1a74001c9bf9dadb77222dbbaef2f6279  base_fm_policy.pt
```
