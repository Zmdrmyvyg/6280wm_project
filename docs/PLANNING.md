# Planning experiments and report commands

The working directory selects the model family. The paper submits the team's goal-conditioned policy and Fourier model with SQP. The additional study keeps the course policy, world model and goal archive frozen.

| Working directory | Policy and world model | Evaluation entry |
|---|---|---|
| Repository root | Trained goal policy and Fourier model | `python -m scripts.evaluate` for the six planner ports, `python -m dinowm_baseline.evaluate_pipeline` for comparisons at a common noise level |
| [course_planning](../course_planning/) | Course policy and course world model | `python -m scripts.evaluate` in that subdirectory, including `--official` for native course JSON |
| Repository root, offline | Archived course CSV files only | `python -m scripts.course_results` |

## Reproduce the frozen-model numbers without running a simulation

From the repository root with NumPy installed, run the following.

```bash
python -m scripts.course_results
python course_planning/results/continuation/verify.py
python course_planning/results/frozen/verify.py
```

The first command computes the reported means, episode times, paired differences, timing estimates and failure counts. The two archive checks also validate the official split and historical imports. Each complete score uses 300 scenes crossed with policy seeds 0, 2 and 3. The two pilot rows have 48 episodes each.

| Study | Configuration | Episodes | Mean peak | Mean agent s |
|---|---|---:|---:|---:|
| Continuation, RTX 6000 Ada | 16 fresh plus retained | 900 | 1.5411 | 33.60 |
| | 32 fresh plus retained | 900 | 1.7411 | 51.15 |
| | 128 fresh plus retained | 900 | 2.0000 | 156.12 |
| 32 total, T4 | `timed` | 900 | 2.2011 | 65.99 |
| | `midpoint` | 900 | 2.2822 | 73.47 |
| | `clean_prefix` | 900 | 2.2056 | 138.87 |
| | `antithetic` | 900 | 2.1144 | 61.93 |
| | `antithetic_feedback` | 900 | 2.1322 | 63.00 |

- The score is the mean of `max_placed`. The plot uses the mean of `agent_s` for the same 900 episodes. Timed's historical run ID is `full-policy-only`.
- The Continuation time ratios are **1.005×, 1.545× and 5.041×**. Each divides mean episode seconds by the 16-fresh course planner's mean on 126 shared pairs from the same campaign. Campaign 03 supplies the first two baselines and campaign 06 the last. The original `compute_ratio` in [runs.csv](../course_planning/results/continuation/runs.csv) measures time per block. The paper computes time per episode from [episodes.csv](../course_planning/results/continuation/episodes.csv).
- These are subset estimates. The T4 trials have no reliable same-GPU baseline for the 3× limit. The A6000 measurements belong to the separate trained-policy comparisons.
- Paired intervals use 10,000 draws of 300 scenes with replacement, NumPy seed 6280, keeping the three policy seeds for each scene together. They are descriptive after planner selection on the validation set.
- Full [planner catalog](../course_planning/PLANNERS.md), [trial report](../course_planning/REPORT.md), [frozen logs](../course_planning/results/frozen/) and [early logs](../course_planning/results/continuation/). The calibrated stereo and scripted controller archive is excluded.

## Appendix A · Course planner replay

Use the [course setup](../course_planning/README.md#setup) with starter revision `9540172640099ac764e3eeca52d09265dbb018fb`. From the team repository root set the absolute path before changing directories. The example assumes the two checkouts are siblings.

```bash
export CIS6280_ROOT="$(cd ../cis6280-final-project && pwd)"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cd course_planning
python -m scripts.evaluate --planner midpoint --num_candidate 32 --official --check
```

`--check` verifies inputs and loads the implementation without starting an episode. The commands below are **individual replay choices**. Each full command runs 900 episodes. Use a fresh output directory for different runtime settings. The historical logs came from the course `run_episode` loop with separate scheduling. Append `--official` to a full command to generate three **new** course JSONs using `evaluate.main()`. The historical CSVs cannot substitute for those JSONs.

```bash
# Fixed-budget comparisons
python -m scripts.evaluate --planner timed               --num_candidate 32 --workers 4 --gpus 0 --out runs/eval
python -m scripts.evaluate --planner midpoint            --num_candidate 32 --workers 4 --gpus 0 --out runs/eval
python -m scripts.evaluate --planner clean_prefix        --num_candidate 32 --workers 4 --gpus 0 --out runs/eval
python -m scripts.evaluate --planner antithetic          --num_candidate 32 --workers 4 --gpus 0 --out runs/eval
python -m scripts.evaluate --planner antithetic_feedback --num_candidate 32 --workers 4 --gpus 0 --out runs/eval

# Pilot only, independent vs. timeout and queue reset
python -m scripts.evaluate --planner independent --num_candidate 32 --workers 4 --gpus 0 --screen 16 --draw-seed 628026 --policy-seeds 0 2 3 --out runs/eval
python -m scripts.evaluate --planner timed       --num_candidate 32 --workers 4 --gpus 0 --screen 16 --draw-seed 628026 --policy-seeds 0 2 3 --out runs/eval

# Historical width comparison, N fresh plus up to one retained
python -m scripts.evaluate --planner continuation --historical --num_candidate 16  --workers 4 --gpus 0 --out runs/eval
python -m scripts.evaluate --planner continuation --historical --num_candidate 32  --workers 4 --gpus 0 --out runs/eval
python -m scripts.evaluate --planner continuation --historical --num_candidate 128 --workers 4 --gpus 0 --out runs/eval

# A new baseline run on the same GPU
python -m scripts.evaluate --planner goal --num_candidate 16 --workers 4 --gpus 0 --out runs/eval
```

The published 1.27 and 1.41 values come from the [course benchmark](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/planning/README.md#benchmark-to-beat). The `--historical` option is for archived configurations only. Normal planning uses a maximum of 32 total slots.

## Goal-policy versions

Return to the team repository root. Use the team environment, the simulator assets and the 91k weights. On a fresh checkout with a current GitHub CLI authenticated for this private repository, the release files can be installed as follows. The goal archive is the original one from the course setup.

```bash
python -m scripts.setup_simulator
gh release download best-2.370 -R Zmdrmyvyg/6280wm_project -p policy.pt -p count.pt -D checkpoints
gh release download dino-fourier-dualview-91k -R Zmdrmyvyg/6280wm_project -p encoder.pt -p wm.pt -D checkpoints
cp "$CIS6280_ROOT/dataset/goals/scripted-val300-every80/goals.npz" checkpoints/goals.npz
python -m scripts.evaluate_transfer
```

The transfer runner verifies the goal policy, encoder, Fourier checkpoint and course goals. Both the 91k and original packaged 19k Fourier hashes are recognized. All six transfers encode the supplied RGB goals at reset. The original four root commands still use `scripts.verify_assets` with the original packaged 19k files including `goal_latents.pt`. Keep separate checkpoint directories for the two releases.

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m scripts.evaluate --planner midpoint --noise 0.3 --num_candidate 32 --out runs/goal
```

All six root selections use the goal-conditioned policy and the team's clock. Each executes one five-control block, then replans. The ports default to noise 0.3 and 32 total slots. These commands do not reproduce the frozen-model scores above.

| Root name | Slot limits | Goal-policy behavior |
|---|---|---|
| `continuation` | 3–32 | Reserve one slot for the shifted previous winner. A total of 32 uses the `rank31+1` sampling rule in the transfer runner. |
| `timed` | 1–32 | Independent Euler trajectories with closest-approach scoring until the branch's current goal deadline. |
| `midpoint` | 1–32 | Five midpoint steps, ten policy evaluations. |
| `clean_prefix` | 8, 16, 24, 32 | Keep one block of the best four initial plans and average across completions. Use independent proposals when the remaining horizon is one. |
| `antithetic` | even, 2–32 | Pair noise draws and their negatives. |
| `antithetic_feedback` | even, 2–32 | Adjust scores using prediction errors from executed blocks. |

The course Timed configuration queues two blocks and advances on proximity or timeout. The goal-policy version binds goals to the trained 16-block schedule and the remaining time. Its last goal uses the branch's rolling horizon. All five closest-approach variants clip the native actions before Fourier prediction.

The transfer runner writes to `<out>/goal_transfers/<release>/<variant>/`. The variant includes the total budget, noise and optional CUDA cache setting. This keeps every original experiment directory separate even when the same `--out` is supplied. The five sampled-path planners plus Continuation use the root `scripts.evaluate` command. The original `dinowm_baseline.evaluate_pipeline` accepts its original planner choices.

## Appendix A · Goal-policy comparisons

Use the [team environment](../dinowm_baseline/README.md#run), including its pinned stable-worldmodel dependency, for the following commands. The original trained-model comparison uses the pipeline below. The direct pipeline defaults to noise 1, so specify the noise explicitly. Use `policy_only`, `cem`, `sqp` and `sqp_tvlqr` at 1 or 0.3 for the main comparison. Keep the same checkpoint directory and renderer throughout. The original `rank128+1` result is documented in the [team run summary](../dinowm_baseline/scripts/README.md). Its candidate count predates the new 32-slot budget.

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH=third_party/course
python -m dinowm_baseline.evaluate_pipeline --pipeline . --goals checkpoints/goals.npz --planner policy_only --noise 1 --out runs/comparison
python -m dinowm_baseline.evaluate_pipeline --pipeline . --goals checkpoints/goals.npz --planner rank --noise 1 --out runs/comparison
python -m dinowm_baseline.evaluate_pipeline --pipeline . --goals checkpoints/goals.npz --planner rank128+1 --noise 1 --out runs/comparison
python -m dinowm_baseline.evaluate_pipeline --pipeline . --goals checkpoints/goals.npz --planner sqp --noise 0.3 --out runs/comparison
```

The trained pipeline writes per-episode records. A summary requires a complete set. Use the team’s separate official-evaluation entry point and original course JSONs when assembling the submission.

## Checks without benchmark runs

```bash
PYTHONPATH=third_party/course python -m unittest -v tests.test_planner_entry dinowm_baseline.test_transfer_planner
# Original packaged tests require the 19k setup and goal_latents.pt
PYTHONPATH=third_party/course python -m unittest -v tests.test_packaged_pipeline
(cd course_planning && python -m unittest discover -s tests)
```
