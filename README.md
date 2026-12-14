# CIS 6280 planning experiments

**[Read the experiment report](REPORT.md)** · [Score versus compute](REPORT.md#score-versus-compute) · [Planner architecture](REPORT.md#planner-architecture) · [Results by design](REPORT.md#results-by-design)

Choose a planner by name and evaluate it with the released [course policy, world model, goal images and simulator](https://github.com/GMLR-Penn/cis6280-final-project/tree/9540172640099ac764e3eeca52d09265dbb018fb/assignment/planning). This standalone branch covers planning experiments from the early Continuation study through the final 32-candidate comparisons. The team's goal-conditioned policy and Fourier world-model transfer runs live separately.

**Midpoint had the highest mean peak in the frozen-policy comparison, 2.2822 boxes over 900 episodes.** The target was 2.5. Every full score below uses the same 300 validation scenes and policy seeds 0, 2 and 3. The metric averages the largest supported stack observed during each episode. Final stack size and terminal success are recorded separately.

| Planner | Total candidate slots | Peak sum / 900 | Mean peak | Agent ms per block | What changes |
| --- | ---: | ---: | ---: | ---: | --- |
| [`midpoint`](planners/frozen/midpoint_policy_agent.py) | 32 | 2,054 | **2.2822** | 208.34 | Five midpoint steps use the same ten policy evaluations as Euler. |
| [`clean_prefix`](planners/frozen/clean_prefix_agent.py) | 32 | 1,985 | 2.2056 | 393.24 | Rank 16 plans and sample 16 endings for four promising prefixes. Choose by group mean cost. |
| [`timed`](planners/frozen/timed_goal_agent.py) | 32 | 1,981 | 2.2011 | 186.96 | Rank independent plans by closest approach and advance an overdue subgoal after 24 observation blocks. |
| [`antithetic_feedback`](planners/frozen/antithetic_feedback_agent.py) | 32 | 1,919 | 2.1322 | 179.05 | Combine mirrored noise with [forecast-error corrections](planners/frozen/residual_feedback_agent.py) to the score. |
| [`antithetic`](planners/frozen/antithetic_policy_agent.py) | 32 | 1,903 | 2.1144 | 175.60 | Pair 16 Gaussian draws with their negatives. |

All five use the released planner's observation interface, policy noise scale 0.35, 16-block predictions and two executed blocks per replan. An observed waypoint change can clear the queue sooner. The [shared scoring code](planners/frozen/elite_noise_agent.py) clips imagined controls to the execution limits. Timing depends on hardware, precision and concurrent work.

## Choose a planner

Browse the [planner index](PLANNERS.md) for a design summary and source link for every preset. From the branch root, list designs or inspect a configuration with Python 3.10+ and no model downloads.

```bash
python -m scripts.evaluate --list-planners
python -m scripts.evaluate --planner midpoint --dry-run
python -m scripts.evaluate --planner clean_prefix --num_candidate 16 --dry-run
```

After [setup](#setup), each of these commands runs a **full 900-episode evaluation**. Select the one you want. Each design, budget and evaluation scope has a separate output directory.

```bash
python -m scripts.evaluate --planner midpoint --out runs/eval
python -m scripts.evaluate --planner clean_prefix --out runs/eval
python -m scripts.evaluate --planner timed --out runs/eval
python -m scripts.evaluate --planner antithetic_feedback --out runs/eval
python -m scripts.evaluate --planner antithetic --out runs/eval
python -m scripts.evaluate --planner policy_only --out runs/eval
python -m scripts.evaluate --planner goal --num_candidate 16 --out runs/eval
```

`policy_only` is the released single-sample policy without goal scoring. `goal` is the released terminal-distance planner. The historical directory called `full-policy-only` contains the **Timed** experiment.

For development, use a separate screen. This example draws eight scenes without replacement and runs three seeds on each. Screens always carry a separate label. Only a full evaluation produces a benchmark score.

```bash
python -m scripts.evaluate --planner midpoint --num_candidate 16 --screen 8 \
  --draw-seed 628025 --policy-seeds 0 2 3 --workers 1 --out runs/eval
```

### Course reports

The default runner calls the course [`run_episode`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/evaluate.py#L92) for simulation and scoring, with local scheduling and output. The historical results in this archive came from experiment runners using that loop. They are development records. The original Continuation runner also added planner choices to the agent factory.

For **native course JSON**, use the following full-run command. It calls the released `evaluate.main()`, binding the requested planner in each worker. The course code generates the scene list, runs episodes and writes one report per seed under `runs/eval/midpoint-n32/official/`. The reports contain the course checkout revision and compact planner selector. The resolved planner configuration and source digest are saved beside that directory in `official-run.json`. Native mode requires a fresh destination and does not resume. It never converts archived records into native reports.

```bash
python -m scripts.evaluate --planner midpoint --official --out runs/eval
```

### Candidate budgets and historical comparisons

`--num_candidate N` counts all slots per decision, including retained plans and refinements, up to 32. Omit it for the stored preset. CleanPrefix reserves half the slots for completions and uses up to four equal-sized groups. Antithetic leaves one ordinary draw for an odd budget. Fixed-shape CUDA graphs require 32 slots. An unsupported budget raises an error before launch.

```bash
python -m scripts.evaluate --planner continuation --num_candidate 32 --out runs/eval
python -m scripts.evaluate --planner bank_continuation --num_candidate 32 --out runs/eval
python -m scripts.evaluate --planner stall_continuation --num_candidate 32 --out runs/eval
python -m scripts.evaluate --planner continuation_confirmed --num_candidate 32 --out runs/eval
python -m scripts.evaluate --planner continuation_clip --num_candidate 32 --out runs/eval
python -m scripts.evaluate --planner rgb_guard_continuation --num_candidate 32 --out runs/eval
```

The original Continuation study counted **fresh proposals**. It could rank one additional shifted winner. The first command above allocates 31 fresh samples plus up to one winner. The bank version reserves four slots. For exact historical counts, add `--historical`. The 32- and 128-fresh experiments exceed the current total budget.

| Archived Continuation run | Max plans scored | Mean peak over 900 | Compute vs matched baseline |
| --- | ---: | ---: | ---: |
| 16 fresh | 17 | 1.5411 | 1.015× |
| 32 fresh | 33 | 1.7411 | 1.560× |
| 128 fresh | 129 | 2.0000 | 5.139× |

```bash
python -m scripts.evaluate --planner continuation --num_candidate 128 --historical --dry-run
```

[Early campaign records](results/continuation/README.md) explain the 126-case timing comparisons and imported screen records. [Frozen-planner records](results/frozen/README.md) include per-episode metrics, configurations, source checksums, run times, and available VM estimates. The original validation set was also used for planner selection. Scores can vary between reruns.

### Where the experiments live

| Location | Contents |
| --- | --- |
| [Early presets](planners/continuation/presets.json) | Scoring, refinement, plan reuse, memory banks, stall refresh, arrival tests and RGB guards |
| [Later presets](planners/frozen/presets.json) | Policy sampling, timing, gradients, feedback, prefix completion, phase switches and CUDA variants |
| [Registry](planners/registry.py) | Maps names to classes, checks budgets and keeps old candidate accounting explicit |
| [Stereo archive](planners/stereo/) | Separate controllers using geometry, hand calibration and direct actions. Access requires `--allow-stereo`. Their scores are excluded from the frozen-policy comparison. |
| [Early runs](results/continuation/runs.csv) and [later runs](results/frozen/runs.csv) | All 170 recorded runs, including partial campaigns, screens, timing probes and validation runs |
| [Evaluation](scripts/benchmark.py) | Resumable workers using the course episode function |

The catalogs include experimental designs with no 900-episode claim. For example, `wrist_search` applies wrist corrections and `refinement` perturbs action blocks directly. A preset's presence does not establish competition eligibility.

## Setup

Use Linux with a CUDA-capable GPU for evaluation. The branch imports a pinned course checkout. Keep it beside this repository or set `CIS6280_ROOT` to its absolute path. No changes to the course source are required. If you already have this checkout and its three released artifacts, activate its environment and skip the downloads.

```bash
export CIS6280_ROOT="$(pwd)/../cis6280-final-project"
git clone https://github.com/GMLR-Penn/cis6280-final-project.git "$CIS6280_ROOT"
git -C "$CIS6280_ROOT" checkout --detach 9540172640099ac764e3eeca52d09265dbb018fb
bash "$CIS6280_ROOT/scripts/setup.sh"
source "$CIS6280_ROOT/.venv/bin/activate"
hf download YongYong/cis6280-stack-world-models-v2 \
  jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt \
  --local-dir "$CIS6280_ROOT/checkpoints"
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset \
  goals/scripted-val300-every80/goals.npz --local-dir "$CIS6280_ROOT/dataset"
```

Select a rendering backend installed on the host. EGL is the default. For software rendering set both variables to `osmesa`. Policy and world-model inference still require CUDA. The check verifies the course source, model files, hand assets, goal hashes and 300-scene list without launching the simulator.

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python -m scripts.evaluate --planner midpoint --check
```

### Resume and account for compute

The default is one worker on GPU 0. Use `--workers 4 --gpus 0` for the worker layout of the five later full runs, or distribute workers with `--gpus 0,1`. The original T4 runs used EGL and FP16 policy autocast for those five presets. Other GPUs can choose a different autocast dtype.

Rerun the same command to resume. For example, `runs/eval/midpoint-n32/full/` contains a locked configuration in `manifest.json`, a row per finished episode in `episodes.jsonl`, and `report.json` after all requested pairs finish. The runner rejects duplicate pairs, changed sources or settings and missing episodes. Use a new `--out` for a fresh replicate.

The report includes time per episode, agent milliseconds per five-control block and active wall time through the last completed episode. Pass `--usd-per-hour 0.70` to estimate the cost of that runtime. Idle time between sessions and work lost before a completed record are excluded. Shared VM hours can overlap. Historical dollar estimates in the archive cover cumulative VM uptime at the time of an audit, so they should never be summed.

## Check the archive without launching experiments

The first three commands need only Python. The worker test uses synthetic records to check both output formats in a temporary directory. The final command uses the installed course environment and released checkpoints on CPU. It feeds synthetic RGB frames to each preset and checks the returned control blocks. CUDA graph variants use their eager fallback in this test.

```bash
python -m unittest discover -s tests
python -m results.continuation.verify
python -m results.frozen.verify
python -m tests.check_workers
python -m tests.check_agents --all
```
