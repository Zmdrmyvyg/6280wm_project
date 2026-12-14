# Planning track experiment report

**Midpoint scored 2.2822 mean peak boxes across 900 episodes.** It led the five planners that completed the full benchmark at 32 candidate slots per decision. Its total of 2,054 peak boxes was 73 above Timed and 196 short of the 2,250 needed to average 2.5. Midpoint changed how the policy integrates its denoising steps while keeping the same number of policy calls as Timed.

[Full results](#full-results) · [Score vs. compute](#score-versus-compute) · [Planner architecture](#planner-architecture) · [Continuation](#continuation-and-candidate-count) · [Repository map](#repository-map) · [Results by design](#results-by-design) · [Reproduction](#reproduction)

## Full results

For each episode, the evaluator records the **highest supported stack** at any point. Each full mean is the sum of these peaks divided by 900, using all 300 validation scenes once for each policy seed, 0, 2 and 3. The task uses two RGB views, a four-box target and a maximum of 1,795 control steps. The [course baselines](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/planning/README.md#benchmark-to-beat) are **1.27** for `policy_only` and **1.41** for `goal` with 16 samples. Both are published reference values.

| Planner | Source | Peak sum | 900-episode mean | Mean agent seconds per episode |
| --- | --- | ---: | ---: | ---: |
| `midpoint` | [midpoint_policy_agent.py](planners/frozen/midpoint_policy_agent.py) | 2,054 | **[2.2822](results/frozen/runs.csv#L2)** | 73.47 |
| `clean_prefix` | [clean_prefix_agent.py](planners/frozen/clean_prefix_agent.py) | 1,985 | [2.2056](results/frozen/runs.csv#L3) | 138.87 |
| `timed` | [timed_goal_agent.py](planners/frozen/timed_goal_agent.py) | 1,981 | [2.2011](results/frozen/runs.csv#L4) | 65.99 |
| `antithetic_feedback` | [antithetic_feedback_agent.py](planners/frozen/antithetic_feedback_agent.py) | 1,919 | [2.1322](results/frozen/runs.csv#L5) | 63.00 |
| `antithetic` | [antithetic_policy_agent.py](planners/frozen/antithetic_policy_agent.py) | 1,903 | [2.1144](results/frozen/runs.csv#L6) | 61.93 |

### What changed in each planner

Each design uses the released policy, world model and `goals.npz`. The policy proposes 16-block action sequences, with five controls per block. Starting from recent observations, the world model predicts how each sequence would change the scene in latent space. The planner scores the closest predicted approach to the active goal and queues the first two blocks of the winner. A goal change clears that queue. All five use noise scale 0.35, ten policy evaluations per ordinary sample, mixed-precision policy inference and a 24-observation timeout. The [presets](planners/frozen/presets.json) contain the exact settings.

| Design | Decision rule | Observed result on the same 900 cases |
| --- | --- | --- |
| Timed | Draw 32 independent proposals with Euler integration. Advance on observed arrival or after 24 blocks without arrival. | Reference for the later changes. The historical run directory is named `full-policy-only`. |
| Midpoint | Replace ten Euler steps with five midpoint steps. Each step evaluates the velocity once at the start and once at an estimated halfway state. | Beat Timed on 301 cases, tied on 314 and lost on 285. Mean peak rose by 0.0811 and mean agent time rose by 11.3%. |
| CleanPrefix | Rank 16 plans. For each of the best four, freeze its first two blocks and sample four new endings. Compare the mean cost of the original and four completions per group. | Gained four peak boxes in total over Timed, at 2.10 times its mean agent time. |
| Antithetic | Draw 16 Gaussian noise samples and pair each with its negative. Decode and rank all 32 paths. | Used the least agent time of the five. Its mean was 0.0867 below Timed. |
| Antithetic + feedback | Keep the mirrored proposals. Use [forecast errors](planners/frozen/residual_feedback_agent.py) from executed blocks to correct scoring bias and downweight unreliable latent coordinates. Reliability is 0.45 and bias gain is 0.30. | Gained 16 peak boxes over Antithetic, or 0.0178 per episode. |

### Where performance was lost

Antithetic + feedback reached four boxes most often, but it also finished more episodes without ever placing a box. Midpoint had 36 fewer zero-peak episodes. That difference helps explain why the ranking by average peak differs from the ranking by four-box visits.

| Planner | Peak 0 | Peak 1 | Peak 2 | Peak 3 | Peak 4 | Mean final stack | Task successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Midpoint | 94 | 131 | 262 | 253 | 160 | 1.7056 | 103 |
| CleanPrefix | 119 | 123 | 259 | 252 | 147 | 1.6678 | 98 |
| Timed | 118 | 143 | 226 | 266 | 147 | 1.6211 | 99 |
| Antithetic + feedback | 130 | 161 | 235 | 208 | 166 | 1.6178 | 114 |
| Antithetic | 121 | 167 | 242 | 228 | 142 | 1.5756 | 103 |

Among Midpoint's 94 zero-peak episodes, 58 recorded at least five lift steps. Of its 160 four-box peaks, 56 ended below four. These counts suggest two priorities for follow-up work. Check why the hand sometimes lifts a box without placing it, and why some stacks lose height after reaching four boxes. [Episode records](results/frozen/episodes.csv) include the lift count, placement milestones, peak, terminal count and success flag.

## Score versus compute

![Continuation improved with more fresh samples. At 32 slots Midpoint scored 2.2822 in 73.47 agent seconds per episode, ahead of CleanPrefix at 2.2056 in 138.87 seconds.](results/score-vs-compute.svg)

Each point covers 900 episodes. The panels use different scales to show the spread within each study. The left panel connects three budgets of the same planner. The right panel compares five designs at one budget. Midpoint used about 47% less agent time than CleanPrefix and scored 0.0767 boxes higher.

**Compute and evidence.** The course cap compares mean `agent_s` per episode with the 16-sample goal planner on the same GPU. Given Midpoint's archived time, the baseline would need to average at least 24.49 seconds for Midpoint to meet the 3× cap. The archive lacks a matched full baseline measurement, so eligibility is unverified. [Session times and spending estimates](results/frozen/README.md) are separate from agent time. The dollar estimates measure cumulative VM uptime and cannot be summed across runs.

## Planner architecture

The later planners inherit policy sampling, goal handling and rollout scoring from a small set of shared classes. The tree shows the main inheritance paths.

```text
GoalPlanningAgent                         Released course agent
└── PathCostPlanningAgent                 Noise temperature and closest approach
    └── EliteNoisePlanningAgent           Clipped rollouts and optional refinement
        └── TimedGoalPlanningAgent        Arrival check and subgoal timeout
            ├── MidpointPolicyPlanningAgent      Five midpoint integration steps
            ├── CleanPrefixPlanningAgent         Conditional suffix sampling
            ├── AntitheticPolicyPlanningAgent    Mirrored noise pairs
            └── ResidualFeedbackPlanningAgent    Forecast-error correction

AntitheticPolicyPlanningAgent ───┐
                                ├── AntitheticFeedbackPlanningAgent
ResidualFeedbackPlanningAgent ───┘
```

[PathCost](planners/frozen/path_cost_agent.py) defines the distance score. [EliteNoise](planners/frozen/elite_noise_agent.py) clips imagined controls to the same bounds as execution. [Timed](planners/frozen/timed_goal_agent.py) handles overdue subgoals. The two parents of [Antithetic Feedback](planners/frozen/antithetic_feedback_agent.py) contribute the sampler and the scoring rule to **one** batch of 32 proposals.

## Continuation and candidate count

[Continuation](planners/continuation/continuation.py) shifts the last winner by one block, appends a hold action and scores it against fresh samples. It allows up to 15 consecutive reuses and executes one block per decision. The early runs used terminal distance, a 16-block horizon and an arrival threshold of 0.25.

| Fresh candidates | Maximum plans scored | Episodes | Peak sum | Mean peak boxes | Mean agent seconds per episode |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 17 | 900 | 1,387 | [1.5411](results/continuation/runs.csv#L37) | 33.60 |
| 32 | 33 | 900 | 1,567 | [1.7411](results/continuation/runs.csv#L36) | 51.15 |
| 128 | 129 | 900 | 1,800 | [2.0000](results/continuation/runs.csv#L54) | 156.12 |

Moving from 32 to 128 fresh samples added 0.2589 boxes while mean agent time roughly tripled. The later experiments explored better proposals, scoring and timing within 32 total slots. Hardware, precision and concurrency varied between campaigns, so use the [timing notes](results/continuation/README.md#verification-and-compute) when comparing them.

**Counting convention.** The historical count excludes the remembered plan. The current `--num_candidate 32` reserves one of 32 slots for that plan. To select the archived 32-fresh setting, add `--historical`. The 32- and 128-fresh full runs each reused 126 earlier records from the same configuration and ran 774 more cases. Each final set contains 900 distinct scene and seed pairs.

## Repository map

```text
6280wm-planning/
├── README.md                         Setup and evaluation commands
├── REPORT.md                         Results, design notes and trial tables
├── PLANNERS.md                       Searchable preset index
├── .gitignore                        Local data, runtime outputs and caches
├── planners/
│   ├── registry.py                   Names, classes and candidate budgets
│   ├── continuation/                 Early campaigns
│   │   ├── presets.json
│   │   ├── continuation.py
│   │   ├── bank_continuation.py
│   │   ├── stall_continuation.py
│   │   ├── rgb_guard_continuation.py
│   │   ├── refinement.py
│   │   └── trajectory.py             Shared trajectory scoring interface
│   ├── frozen/                       Later proposals, timing and scoring
│   │   ├── presets.json
│   │   ├── path_cost_agent.py
│   │   ├── elite_noise_agent.py
│   │   ├── timed_goal_agent.py
│   │   ├── midpoint_policy_agent.py
│   │   ├── clean_prefix_agent.py
│   │   ├── antithetic_policy_agent.py
│   │   ├── antithetic_feedback_agent.py
│   │   ├── residual_feedback_agent.py
│   │   ├── gradient_noise_agent.py
│   │   └── low_rank_cem_agent.py
│   └── stereo/                       Separate calibration experiments
│       ├── stereo_boxes.py
│       ├── rgb_recovery_agent.py
│       └── grasp_memory_agent.py
├── scripts/
│   ├── evaluate.py                   Command-line entry
│   ├── official.py                   Course report generation
│   ├── benchmark.py                  Resumable evaluation
│   ├── course.py                     Release checks and worker setup
│   ├── course_files.json             Course source checksums
│   └── catalog.py                    Builds PLANNERS.md
├── results/
│   ├── score-vs-compute.svg          Eight full results across two studies
│   ├── continuation/
│   │   ├── README.md
│   │   ├── runs.csv
│   │   ├── episodes.csv
│   │   ├── protocol.json
│   │   └── verify.py
│   └── frozen/
│       ├── README.md
│       ├── runs.csv
│       ├── episodes.csv
│       ├── manifests.json
│       ├── full_audits.json
│       ├── selections.json
│       └── verify.py
└── tests/
    ├── check_agents.py               Synthetic RGB decisions with released weights
    ├── check_workers.py              Worker and report integration with test data
    ├── test_benchmark.py             Resume and input validation
    └── test_catalog.py               Presets, budgets and historical settings
```

The map shows selected files. The [early results folder](results/continuation/) and [later results folder](results/frozen/) each contain a guide, run summaries, episode-level records and a verification script. The [complete index](PLANNERS.md) links to every implementation. The course checkpoint files and simulator are supplied by a separate [pinned checkout](README.md#setup).

## Results by design

The two archives contain **170 run records**. Of 124 selectable presets, 106 have a run indexed under their name. Nine additional runs recorded diagnostics without a standalone preset. The tables below cover the smaller trials and the separate stereo archive.

Each linked number is **mean peak boxes (episodes)**. Score links point to the corresponding rows in the run tables, which include configuration and timing. A dash means no result for that stage. When a cell lists multiple scores, each uses a separate draw. Compare runs on the same scene list and policy seeds. These development subsets overlap the benchmark scenes.

[Early designs](#early-designs) · [Later designs](#later-designs) · [Incomplete runs](#incomplete-runs) · [Presets without a scored run](#presets-without-a-scored-run) · [Stereo archive](#stereo-archive) · [Diagnostics](#diagnostics)

### Early designs

The **fresh** column counts new policy proposals. Continuation can add a previous winner, the bank can add four plans, and refinement can add eight perturbations. The same planner appears on multiple rows when its budget changed. Campaign 01 included a follow-up draw separate from the initial screen. See the [scene lists and runtime settings](results/continuation/protocol.json).

#### Plan reuse, arrival checks and refinement

| Planner and source | Design | Fresh | Screen | Validation |
| --- | --- | ---: | --- | --- |
| [`continuation`](planners/continuation/continuation.py) | Rescore the shifted winner for up to 15 replans. | 16 | Campaign 02 · [2.1250 (24)](results/continuation/runs.csv#L19)<br>Campaign 03 · [1.4167 (36)](results/continuation/runs.csv#L40) | Campaign 03 · [1.3778 (90)](results/continuation/runs.csv#L45) |
| [`continuation`](planners/continuation/continuation.py) | Rescore the shifted winner for up to 15 replans. | 32 | Campaign 03 · [1.6667 (36)](results/continuation/runs.csv#L39) | Campaign 03 · [1.4222 (90)](results/continuation/runs.csv#L44) |
| [`continuation`](planners/continuation/continuation.py) | Rescore the shifted winner for up to 15 replans. | 64 | Campaign 05 · [2.1389 (36)](results/continuation/runs.csv#L52) | — |
| [`continuation`](planners/continuation/continuation.py) | Rescore the shifted winner for up to 15 replans. | 128 | Campaign 06 · [2.1944 (36)](results/continuation/runs.csv#L57) | Campaign 06 · [2.0556 (90)](results/continuation/runs.csv#L60) |
| [`bank_continuation`](planners/continuation/bank_continuation.py) | Reconsider up to four distinct saved plans after removing their executed blocks. | 16 | Campaign 04 · [1.0833 (36)](results/continuation/runs.csv#L46) | — |
| [`bank_continuation`](planners/continuation/bank_continuation.py) | Reconsider up to four distinct saved plans after removing their executed blocks. | 32 | Campaign 04 · [1.5000 (36)](results/continuation/runs.csv#L47) | — |
| [`stall_continuation`](planners/continuation/stall_continuation.py) | Replace a stalled winner with the best fresh proposal. | 32 | Campaign 04 · [1.2778 (36)](results/continuation/runs.csv#L49) | — |
| [`continuation_confirmed`](planners/continuation/continuation.py) | Require two consecutive observations within the arrival threshold before advancing. | 32 | Campaign 05 · [2.1111 (36)](results/continuation/runs.csv#L51) | — |
| [`continuation_tight`](planners/continuation/continuation.py) | Tighten the relative arrival threshold to 0.15. | 32 | Campaign 05 · [1.9167 (36)](results/continuation/runs.csv#L53) | — |
| [`continuation_clip`](planners/continuation/continuation.py) | Clip actions inside imagined continuation rollouts. | 32 | Campaign 06 · [1.7222 (36)](results/continuation/runs.csv#L56) | — |
| [`rgb_guard_continuation`](planners/continuation/rgb_guard_continuation.py) | Delay advancement when color regions in both camera views persistently disagree with the goal. | 32 | Campaign 06 · [1.8611 (36)](results/continuation/runs.csv#L58) | Campaign 06 · [1.7667 (90)](results/continuation/runs.csv#L61) |
| [`refinement`](planners/continuation/refinement.py) | Rescore eight smooth perturbations of promising plans. | 16 | Campaign 02 · [1.0833 (24)](results/continuation/runs.csv#L28) | — |
| [`continuation_short`](planners/continuation/continuation.py) | Limit reuse to four consecutive replans. | 16 | Campaign 02 · [1.6667 (24)](results/continuation/runs.csv#L17) | — |
| [`continuation_medium`](planners/continuation/continuation.py) | Limit reuse to eight consecutive replans. | 16 | Campaign 02 · [1.9583 (24)](results/continuation/runs.csv#L18) | — |
| [`reference_continuation`](planners/continuation/reference_continuation.py) | Use relative advancement with up to 15 consecutive reuses. | 16 | Campaign 03 · [1.3611 (36)](results/continuation/runs.csv#L42) | — |
| [`reference_continuation_short`](planners/continuation/reference_continuation.py) | Use relative advancement with up to four consecutive reuses. | 16 | Campaign 02 · [1.8333 (24)](results/continuation/runs.csv#L27) | — |
| [`metric_continuation`](planners/continuation/metric_continuation.py) | Rescore the shifted winner using weighted latent error. | 16 | Campaign 03 · [1.2500 (36)](results/continuation/runs.csv#L41) | — |
| [`residual_continuation`](planners/continuation/residual_continuation.py) | Reject a shifted winner after high forecast error. | 16 | Campaign 02 · [1.8750 (24)](results/continuation/runs.csv#L29) | — |

#### Scoring, timing and reference selection

| Planner and source | Design | Fresh | Screen | Validation |
| --- | --- | ---: | --- | --- |
| [`trajectory`](planners/continuation/trajectory.py) | Average terminal distance and closest approach. | 16 | Campaign 01 · [2.3333 (3)](results/continuation/runs.csv#L11) | Campaign 01 · [1.1667 (12)](results/continuation/runs.csv#L14) |
| [`ordered`](planners/continuation/trajectory.py) | Reward ordered visits to the active and next goals. | 16 | Campaign 01 · [1.6667 (3)](results/continuation/runs.csv#L8) | — |
| [`clip`](planners/continuation/trajectory.py) | Clip imagined actions to the execution bounds. | 16 | Campaign 01 · [2.0000 (3)](results/continuation/runs.csv#L5) | — |
| [`path_score`](planners/continuation/path_score.py) | Credit endpoints near the next reference segment. | 16 | Campaign 02 · [1.3333 (24)](results/continuation/runs.csv#L24) | — |
| [`metric`](planners/continuation/metric.py) | Reweight squared errors by inverse latent scale. | 16 | Campaign 02 · [1.7917 (24)](results/continuation/runs.csv#L21) | — |
| [`metric_power2`](planners/continuation/metric.py) | Reweight squared errors by inverse latent variance. | 16 | Campaign 02 · [1.6667 (24)](results/continuation/runs.csv#L22) | — |
| [`reference`](planners/continuation/reference.py) | Use relative distance to the next reference to confirm progress. | 16 | Campaign 02 · [1.6667 (24)](results/continuation/runs.csv#L26) | — |
| [`metric_reference`](planners/continuation/metric_reference.py) | Combine latent weighting with relative goal advancement. | 16 | Campaign 02 · [1.6667 (24)](results/continuation/runs.csv#L23) | — |
| [`recovery`](planners/continuation/recovery.py) | Retarget a confirmed closer reference after a stall. | 16 | Campaign 02 · [1.4583 (24)](results/continuation/runs.csv#L25) | — |
| [`stagnation`](planners/continuation/stagnation.py) | Relax the arrival threshold when visual progress stalls. | 16 | Campaign 02 · [1.3750 (24)](results/continuation/runs.csv#L30) | — |
| [`goal_execute2`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | Execute two blocks between baseline replans. | 16 | Campaign 01 · [1.6667 (3)](results/continuation/runs.csv#L6) | — |
| [`goal_horizon8`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | Score the baseline at an eight-block horizon. | 16 | Campaign 01 · [1.0000 (3)](results/continuation/runs.csv#L7) | — |
| [`goal_tau035`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | Advance the baseline goal at a gap fraction of 0.35. | 16 | Campaign 02 · [1.3333 (24)](results/continuation/runs.csv#L31)<br>Follow-up 01 · [2.0000 (3)](results/continuation/runs.csv#L3) | — |
| [`goal_tau050`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | Advance the baseline goal at a gap fraction of 0.50. | 16 | Campaign 01 · [3.0000 (3)](results/continuation/runs.csv#L9) | Campaign 01 · [1.5833 (12)](results/continuation/runs.csv#L12) |
| [`goal_denoise20`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | Use 20 denoising steps in the baseline. | 16 | Campaign 02 · [1.5000 (24)](results/continuation/runs.csv#L20) | — |

#### Course goal planner in the early campaigns

The [`goal`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) control scores the final latent distance to the current goal. The 16-sample rows illustrate how the same control can vary across different sets of cases.

| Campaign | Stage | Fresh | Mean peak (episodes) |
| --- | --- | ---: | --- |
| 01 | followup-screen | 32 | [1.0000 (3)](results/continuation/runs.csv#L2) |
| 01 | followup-screen | 16 | [1.6667 (3)](results/continuation/runs.csv#L4) |
| 01 | screen | 16 | [2.0000 (3)](results/continuation/runs.csv#L10) |
| 01 | validation | 16 | [2.0000 (12)](results/continuation/runs.csv#L13) |
| 02 | screen | 16 | [1.4167 (24)](results/continuation/runs.csv#L16) |
| 02 | validation | 16 | [1.4000 (90)](results/continuation/runs.csv#L32) |
| 03 | screen | 16 | [1.3056 (36)](results/continuation/runs.csv#L38) |
| 03 | validation | 16 | [1.2667 (90)](results/continuation/runs.csv#L43) |
| 04 | screen | 16 | [1.3333 (36)](results/continuation/runs.csv#L48) |
| 05 | screen | 16 | [1.6389 (36)](results/continuation/runs.csv#L50) |
| 06 | screen | 16 | [1.3889 (36)](results/continuation/runs.csv#L55) |
| 06 | validation | 16 | [1.2889 (90)](results/continuation/runs.csv#L59) |

### Later designs

The **slots** column counts proposals across all stages of a decision. For example, CleanPrefix uses 16 initial trajectories and 16 completions. These results come from the [later run table](results/frozen/runs.csv). The [panel manifest](results/frozen/manifests.json) lists the scenes behind each draw.

One example of selection uncertainty is Antithetic + feedback. It averaged **2.5833 on 48 cases** and **2.1322 on all 900**. Midpoint's own three 48-case means ranged from 1.8542 to 2.5625. No subset replaces a full result.

#### The five finalists and their controls

| Planner and source | Design | Slots | Screen | Validation |
| --- | --- | ---: | --- | --- |
| [`midpoint`](planners/frozen/midpoint_policy_agent.py) | Use five midpoint integration steps for ten policy calls and rank each path by its closest approach to the subgoal. | 32 | [2.3333 (24)](results/frozen/runs.csv#L46) | [2.5625 (48)](results/frozen/runs.csv#L13)<br>[2.1250 (48)](results/frozen/runs.csv#L14)<br>[1.8542 (48)](results/frozen/runs.csv#L15) |
| [`clean_prefix`](planners/frozen/clean_prefix_agent.py) | Rank fresh trajectories, hold the best prefixes fixed and resample their suffixes. Choose by mean group cost. | 32 | [2.3333 (24)](results/frozen/runs.csv#L31) | [2.2083 (48)](results/frozen/runs.csv#L9) |
| [`timed`](planners/frozen/timed_goal_agent.py) | Rank independent policy proposals by closest approach and advance after 24 observation blocks without arrival. | 32 | [2.5000 (8)](results/frozen/runs.csv#L98) | [2.2708 (48)](results/frozen/runs.csv#L23) |
| [`antithetic_feedback`](planners/frozen/antithetic_feedback_agent.py) | Pair opposite noise directions and adjust predicted goal distances with recent forecast errors. | 32 | [2.2917 (24)](results/frozen/runs.csv#L26) | [2.5833 (48)](results/frozen/runs.csv#L7) |
| [`antithetic`](planners/frozen/antithetic_policy_agent.py) | Pair each Gaussian policy input with its negative and rank the decoded paths with the timed planner. | 32 | [2.3750 (24)](results/frozen/runs.csv#L27) | [2.5208 (48)](results/frozen/runs.csv#L8) |
| [`goal`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | Course goal planner with terminal distance scoring. | 16 | [1.0000 (4)](results/frozen/runs.csv#L73) | — |
| [`path_cost`](planners/frozen/path_cost_agent.py) | Narrow the initial noise and score the closest predicted approach to the active subgoal. | 24 | [1.8750 (8)](results/frozen/runs.csv#L91) | — |
| [`independent`](planners/frozen/elite_noise_agent.py) | Sample independent proposals at temperature 0.35 and execute two blocks between replans. | 32 | [2.5000 (8)](results/frozen/runs.csv#L75) | [2.0000 (48)](results/frozen/runs.csv#L18) |
| [`independent_cold`](planners/frozen/elite_noise_agent.py) | Sample independent proposals at temperature 0.20. | 32 | [2.1250 (8)](results/frozen/runs.csv#L74) | — |
| [`independent_warm`](planners/frozen/elite_noise_agent.py) | Sample independent proposals at temperature 0.50. | 32 | [2.0000 (8)](results/frozen/runs.csv#L77) | — |
| [`independent_step`](planners/frozen/elite_noise_agent.py) | Sample independent proposals at temperature 0.35 and replan every block. | 32 | [2.3750 (8)](results/frozen/runs.csv#L76) | — |
| [`timed_step`](planners/frozen/timed_goal_agent.py) | Advance overdue subgoals after 24 observation blocks and replan every block. | 32 | [2.0000 (8)](results/frozen/runs.csv#L99) | — |
| [`elite_noise`](planners/frozen/elite_noise_agent.py) | Spend part of the batch refining the initial noises of the best proposals. | 32 | [1.6250 (8)](results/frozen/runs.csv#L84) | — |
| [`elite_consensus`](planners/frozen/elite_noise_agent.py) | Replan every block and select by agreement among the four best path scores. | 32 | [1.5000 (8)](results/frozen/runs.csv#L82) | — |

#### Proposal generation and reuse

| Planner and source | Design | Slots | Screen | Validation |
| --- | --- | ---: | --- | --- |
| [`trajectory_continuation`](planners/frozen/trajectory_continuation_agent.py) | Keep a suffix of the winning plan while live observations show progress toward the subgoal. | 32 | [2.2500 (8)](results/frozen/runs.csv#L83) | — |
| [`policy_tail_continuation`](planners/frozen/policy_tail_continuation_agent.py) | Preserve blocks from the previous winner and generate a new tail with the frozen policy. | 32 | [1.7500 (12)](results/frozen/runs.csv#L67) | — |
| [`subgoal_replay`](planners/frozen/subgoal_replay_agent.py) | Retrieve paths that previously improved a stalled subgoal in the current episode. | 24 | [2.2500 (8)](results/frozen/runs.csv#L96) | — |
| [`memory_reconditioning`](planners/frozen/memory_reconditioning_agent.py) | Denoise new proposals from successful earlier policy actions under the live observation. | 32 | [1.6250 (8)](results/frozen/runs.csv#L90) | — |
| [`grasp_noise_memory`](planners/frozen/grasp_noise_memory_agent.py) | Reuse finger noise from earlier policy prefixes that made observed progress. | 32 | [1.9583 (24)](results/frozen/runs.csv#L41) | — |
| [`temporal_noise`](planners/frozen/temporal_noise_agent.py) | Shift successful policy noises forward and decode them again from the current observation. | 32 | [2.1667 (12)](results/frozen/runs.csv#L72) | — |
| [`structured_noise`](planners/frozen/structured_noise_agent.py) | Use separate wrist and finger noise scales and correlate neighboring action blocks. | 32 | [2.2500 (8)](results/frozen/runs.csv#L97) | — |
| [`branching_policy`](planners/frozen/branching_policy_agent.py) | Sample suffixes from observations predicted after the best policy prefixes. | 32 | [2.3750 (8)](results/frozen/runs.csv#L79) | — |
| [`recovery_noise`](planners/frozen/recovery_noise_agent.py) | Increase noise for part of the proposal batch when observed progress stalls. | 32 | [2.6250 (8)](results/frozen/runs.csv#L94) | [2.1042 (48)](results/frozen/runs.csv#L22) |
| [`policy_mode`](planners/frozen/policy_mode_agent.py) | Reserve several proposals for low-noise starts, including the deterministic start. | 32 | [1.8750 (8)](results/frozen/runs.csv#L92) | — |
| [`inverse_guided`](planners/frozen/inverse_guided_agent.py) | Use the frozen inverse dynamics head to initialize some first action tokens. | 32 | [0.8750 (8)](results/frozen/runs.csv#L88) | — |
| [`inverse_guided_late`](planners/frozen/inverse_guided_agent.py) | Activate inverse dynamics guidance only after ten blocks on a subgoal. | 32 | [1.8750 (8)](results/frozen/runs.csv#L89) | — |
| [`low_rank_cem`](planners/frozen/low_rank_cem_agent.py) | Fit a low-rank noise distribution to elite proposals and shift it forward at the next replan. | 32 | [2.1250 (24)](results/frozen/runs.csv#L43) | — |
| [`gradient_noise`](planners/frozen/gradient_noise_agent.py) | Differentiate a short imagined prefix to adjust a subset of policy input noises. | 32 | [2.2500 (12)](results/frozen/runs.csv#L65) | [2.3542 (48)](results/frozen/runs.csv#L17) |
| [`gradient_context`](planners/frozen/gradient_context_agent.py) | Use the world model to refine the policy conditioning latent for a few proposals. | 32 | [1.5000 (12)](results/frozen/runs.csv#L64) | — |
| [`stalled_gradient`](planners/frozen/stalled_gradient_agent.py) | Apply gradient guidance to policy noise only during a plateau. | 32 | [1.7500 (12)](results/frozen/runs.csv#L71) | — |
| [`warm_suffix`](planners/frozen/warm_suffix_agent.py) | Denoise successful plan suffixes again from the current observation. | 32 | [1.8611 (36)](results/frozen/runs.csv#L58) | — |

#### Subgoals and recovery

| Planner and source | Design | Slots | Screen | Validation |
| --- | --- | ---: | --- | --- |
| [`reference_proposal`](planners/frozen/reference_proposal_agent.py) | Condition some proposals on nearby supplied subgoal images after a stall. | 32 | [2.1250 (8)](results/frozen/runs.csv#L95) | — |
| [`gap_timed_goal`](planners/frozen/gap_timed_goal_agent.py) | Give larger jumps between consecutive latent subgoals more time. | 32 | [2.7500 (8)](results/frozen/runs.csv#L86) | [2.1458 (48)](results/frozen/runs.csv#L21) |
| [`gap_recovery`](planners/frozen/gap_recovery_agent.py) | Combine gap-dependent subgoal timeouts with broader proposals during stalls. | 32 | [2.7500 (8)](results/frozen/runs.csv#L85) | [2.1667 (48)](results/frozen/runs.csv#L20) |
| [`reachable_goal`](planners/frozen/reachable_goal_agent.py) | Check whether the same batch can reach a neighboring subgoal during a stall. | 32 | [2.2500 (8)](results/frozen/runs.csv#L93) | — |
| [`chroma_arrival`](planners/frozen/chroma_arrival_agent.py) | Check color agreement in the frozen encoder before confirming subgoal arrival. | 32 | [2.7500 (8)](results/frozen/runs.csv#L80) | [2.0833 (48)](results/frozen/runs.csv#L19) |
| [`appearance_connectivity`](planners/frozen/appearance_connectivity_agent.py) | Confirm arrival using the visible areas of connected color regions in both RGB views. | 32 | [2.0833 (12)](results/frozen/runs.csv#L60) | — |
| [`latent_backtrack`](planners/frozen/latent_backtrack_agent.py) | Retry a timed-out subgoal when the next one stops improving. | 32 | [1.9167 (12)](results/frozen/runs.csv#L61) | — |
| [`path_relocalization`](planners/frozen/path_relocalization_agent.py) | Align recent observations to the ordered reference sequence before retrying a missed subgoal. | 32 | [1.7500 (12)](results/frozen/runs.csv#L69) | — |
| [`stall_escape`](planners/frozen/stall_escape_agent.py) | Reward paths that leave a recently visited latent region after progress stalls. | 32 | [2.0000 (12)](results/frozen/runs.csv#L63) | — |
| [`reference_stride`](planners/frozen/reference_stride_agent.py) | Visit every second reference image while keeping the first and last subgoals. | 32 | [2.0833 (12)](results/frozen/runs.csv#L62) | — |
| [`cadence_branch`](planners/frozen/cadence_branch_agent.py) | Try a later reference if forecasts show no sustained arrival at the active goal. | 32 | [2.2500 (24)](results/frozen/runs.csv#L29) | — |
| [`confirmed_anchor`](planners/frozen/confirmed_anchor_agent.py) | Temporarily aim for the successor of a recently confirmed reference during a stall. | 32 | [2.1250 (24)](results/frozen/runs.csv#L32) | — |
| [`reference_library`](planners/frozen/reference_library_agent.py) | Sample and replay policy proposals conditioned on reference images from this episode. | 32 | [2.0000 (24)](results/frozen/runs.csv#L51) | — |
| [`terminal_rescue`](planners/frozen/terminal_rescue_agent.py) | Offer alternate policy motions after repeated stalls at the final subgoal. | 32 | [1.8750 (24)](results/frozen/runs.csv#L57) | — |
| [`adaptive_commitment`](planners/frozen/adaptive_commitment_agent.py) | Continue a plan for up to four blocks while its forecasts agree with observations. | 32 | [2.2083 (24)](results/frozen/runs.csv#L25) | — |

#### Scoring and forecast feedback

| Planner and source | Design | Slots | Screen | Validation |
| --- | --- | ---: | --- | --- |
| [`appearance_cost`](planners/frozen/appearance_cost_agent.py) | Weight latent errors by how the encoder responds to desaturated subgoal images. | 32 | [2.3750 (8)](results/frozen/runs.csv#L78) | — |
| [`chroma_goal`](planners/frozen/chroma_goal_agent.py) | Discount latent changes that persist when the subgoal images lose their color. | 32 | [2.5000 (8)](results/frozen/runs.csv#L81) | — |
| [`inverse_consistency`](planners/frozen/inverse_consistency_agent.py) | Penalize disagreement between candidate actions and the inverse predictions for their imagined transitions. | 32 | [2.2500 (8)](results/frozen/runs.csv#L87) | — |
| [`persistent`](planners/frozen/timed_goal_agent.py) | Rank the closest pair of consecutive predicted embeddings against the active subgoal. | 32 | [2.0000 (12)](results/frozen/runs.csv#L66) | — |
| [`reference_sensitivity`](planners/frozen/reference_sensitivity_agent.py) | Emphasize encoder directions that respond to color and edge changes in the subgoal images. | 32 | [1.5000 (12)](results/frozen/runs.csv#L70) | — |
| [`residual_feedback`](planners/frozen/residual_feedback_agent.py) | Adjust rollout rankings using forecast bias and reliability measured on executed actions. | 32 | [2.3333 (24)](results/frozen/runs.csv#L55) | [2.2292 (48)](results/frozen/runs.csv#L16) |
| [`feedback_bias`](planners/frozen/residual_feedback_agent.py) | Apply a recent forecast bias correction without changing reliability weights. | 32 | [2.0833 (24)](results/frozen/runs.csv#L28) | — |
| [`feedback_reliability`](planners/frozen/residual_feedback_agent.py) | Reduce the influence of unreliable coordinates without a bias correction. | 32 | [1.9167 (24)](results/frozen/runs.csv#L54) | — |
| [`directional_feedback`](planners/frozen/directional_feedback_agent.py) | Reduce the influence of correlated forecast errors along recent residual directions. | 32 | [2.1250 (24)](results/frozen/runs.csv#L34) | — |
| [`deadline`](planners/frozen/deadline_agent.py) | Penalize lateness relative to the reference interval when ranking mirrored proposals. | 32 | [2.3750 (24)](results/frozen/runs.csv#L33) | [2.1667 (48)](results/frozen/runs.csv#L10) |
| [`optimism_feedback`](planners/frozen/optimism_feedback_agent.py) | Penalize late predicted improvements after repeated shortfalls on executed prefixes. | 32 | [2.1250 (24)](results/frozen/runs.csv#L48) | — |
| [`prefix_support`](planners/frozen/prefix_support_agent.py) | Score each executable prefix using outcomes of proposals with similar first blocks. | 32 | [2.0000 (24)](results/frozen/runs.csv#L49) | — |
| [`flow_effort`](planners/frozen/flow_effort_agent.py) | Penalize excessive denoising effort on the blocks that will be executed. | 32 | [1.9167 (24)](results/frozen/runs.csv#L38) | — |
| [`reference_progress`](planners/frozen/reference_progress_agent.py) | Favor paths that advance along the direction of recent reference transitions. | 32 | [2.2083 (24)](results/frozen/runs.csv#L52) | — |
| [`reference_tube`](planners/frozen/reference_tube_agent.py) | Score ordered progress between consecutive reference embeddings. | 32 | [2.1667 (24)](results/frozen/runs.csv#L53) | — |
| [`action_continuity`](planners/frozen/action_continuity_agent.py) | Penalize jumps in the next action while the current plan is making progress. | 32 | [2.1250 (24)](results/frozen/runs.csv#L24) | — |
| [`discounted_progress`](planners/frozen/discounted_progress_agent.py) | Give earlier predicted improvements more weight than later ones. | 32 | [1.9167 (24)](results/frozen/runs.csv#L35) | — |
| [`checkpoint_metric`](planners/frozen/checkpoint_metric_agent.py) | Scale latent distances with statistics from the released checkpoint. | 32 | [2.0625 (16)](results/frozen/runs.csv#L30) | — |
| [`forecast_handoff`](planners/frozen/forecast_handoff_agent.py) | Break ties using agreement with the upcoming blocks of a reliable previous plan. | 32 | [2.1667 (24)](results/frozen/runs.csv#L40) | — |

#### Integration schedules and prefix selection

| Planner and source | Design | Slots | Screen | Validation |
| --- | --- | ---: | --- | --- |
| [`pyramid`](planners/frozen/timed_goal_agent.py) | Run the timed planner with a lag of one between adjacent denoising schedules. | 32 | [1.8333 (12)](results/frozen/runs.csv#L68) | — |
| [`mixed_solver`](planners/frozen/mixed_solver_agent.py) | Split proposals between Euler and midpoint integration with the same policy call count. | 32 | [1.9583 (24)](results/frozen/runs.csv#L47) | — |
| [`warped_midpoint`](planners/frozen/warped_midpoint_agent.py) | Use shorter midpoint intervals during the high-noise part of denoising. | 32 | [2.1667 (24)](results/frozen/runs.csv#L59) | — |
| [`progress_switch`](planners/frozen/progress_switch_agent.py) | Start with conditional prefix ranking and switch to midpoint after confirmed halfway progress. | 32 | [2.1250 (24)](results/frozen/runs.csv#L50) | — |
| [`midpoint_to_timed`](planners/frozen/midpoint_to_timed_agent.py) | Start with midpoint and switch to timed Euler sampling after confirmed halfway progress. | 32 | [2.0833 (24)](results/frozen/runs.csv#L45) | — |
| [`staged_feedback`](planners/frozen/staged_feedback_agent.py) | Start with midpoint, switch to Euler and enable mirrored sampling with feedback late in the episode. | 32 | [2.0417 (24)](results/frozen/runs.csv#L56) | — |
| [`late_suffix_mirroring`](planners/frozen/late_suffix_mirroring_agent.py) | Pair the noise in unexecuted suffixes after a late confirmed arrival. | 32 | [1.7500 (24)](results/frozen/runs.csv#L42) | — |
| [`forecast_gated_prefix`](planners/frozen/forecast_gated_prefix_agent.py) | Test alternate suffixes when forecast errors indicate that the prefixes are distinguishable. | 32 | [1.8333 (24)](results/frozen/runs.csv#L39) | — |
| [`executed_prefix_context`](planners/frozen/executed_prefix_context_agent.py) | Condition eight proposals on a prior observation and its two executed action blocks. | 32 | [2.4375 (16)](results/frozen/runs.csv#L36) | [1.8333 (24)](results/frozen/runs.csv#L11) |
| [`executed_prefix_horizon`](planners/frozen/executed_prefix_context_agent.py) | Use the same forecast horizon as the executed-history planner with fresh proposals only. | 32 | [1.6875 (16)](results/frozen/runs.csv#L37) | [1.9167 (24)](results/frozen/runs.csv#L12) |
| [`midpoint_then_clean_prefix`](planners/frozen/midpoint_then_clean_prefix_agent.py) | Start with midpoint and switch to conditional prefix ranking after confirmed halfway progress. | 32 | [2.2500 (24)](results/frozen/runs.csv#L44) | — |

### Incomplete runs

Four early runs ended before the requested pairs were complete. The means describe only the observed portion. The partial course baseline cannot establish a complete same-GPU timing comparison.

| Planner and source | Intended stage | Requested episodes | Observed mean peak (episodes) |
| --- | --- | ---: | --- |
| [`goal`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | full | 900 | [1.4083 (387)](results/continuation/runs.csv#L15) |
| [`continuation_medium`](planners/continuation/continuation.py) | validation | 90 | [1.2500 (4)](results/continuation/runs.csv#L33) |
| [`continuation`](planners/continuation/continuation.py) | validation | 90 | [1.7500 (4)](results/continuation/runs.csv#L34) |
| [`residual_continuation`](planners/continuation/residual_continuation.py) | validation | 90 | [1.2222 (18)](results/continuation/runs.csv#L35) |

### Presets without a scored run

The following presets have no completed quality evaluation recorded under their exact name in the two archives. The course publishes the 1.27 baseline for `policy_only`. The [BF16 pilot](results/continuation/README.md#what-each-campaign-tested) for `precision_continuation` measured a 1.035× speedup on 24 inputs. Synthetic control tests and timing probes do not establish a stacking score.

| Planner and source | Design | Default slots |
| --- | --- | ---: |
| [`policy_only`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | Course policy, one sample and no goal scoring. | 1 |
| [`precision_continuation`](planners/continuation/precision_continuation.py) | Use native CUDA BF16 policy sampling when supported. | 17 |
| [`consensus`](planners/frozen/consensus_agent.py) | Choose the policy proposal closest to the mean first block among the four best terminal scores. | 16 |
| [`diffusion_continuation`](planners/frozen/diffusion_continuation.py) | Shift the last winner and denoise warm proposals from partway through the flow schedule. | 32 |
| [`early_detour_commitment`](planners/frozen/early_detour_commitment_agent.py) | Follow an early detour in a winning trajectory after live observations confirm its forecast. | 32 |
| [`history_then_clean_prefix`](planners/frozen/history_then_clean_prefix_agent.py) | Condition some early proposals on executed actions and later switch to conditional prefix ranking. | 32 |
| [`history_root_completion`](planners/frozen/history_root_completion_agent.py) | Complete promising prefixes from both fresh proposals and proposals conditioned on history. | 32 |
| [`wide_opening_clean_prefix`](planners/frozen/wide_opening_clean_prefix_agent.py) | Start with 24 fresh paths and eight completions, then split the budget equally. | 32 |
| [`wrist_search`](planners/frozen/wrist_search_agent.py) | Test direct wrist corrections around frozen-policy anchors. This diagnostic changes the policy actions. | 32 |
| [`rgb_recovery`](planners/stereo/rgb_recovery_agent.py) | Use calibrated stereo estimates and scripted actions to recover a stalled grasp. | 32 |
| [`checkpoint_metric_graph`](planners/frozen/single_solver_graph_agent.py) | Use CUDA graph replay for checkpoint metric. | 32 |
| [`executed_prefix_context_graph`](planners/frozen/executed_prefix_graph_agent.py) | Use CUDA graph replay for executed prefix context. | 32 |
| [`history_then_clean_prefix_graph`](planners/frozen/history_then_clean_graph_agent.py) | Use CUDA graph replay for history then clean prefix. | 32 |
| [`late_suffix_mirroring_graph`](planners/frozen/single_solver_graph_agent.py) | Use CUDA graph replay for late suffix mirroring. | 32 |
| [`midpoint_graph`](planners/frozen/single_solver_graph_agent.py) | Use CUDA graph replay for midpoint. | 32 |
| [`midpoint_to_timed_graph`](planners/frozen/phase_graph_agent.py) | Use CUDA graph replay for midpoint to timed. | 32 |
| [`staged_feedback_graph`](planners/frozen/phase_graph_agent.py) | Use CUDA graph replay for staged feedback. | 32 |
| [`timed_graph`](planners/frozen/single_solver_graph_agent.py) | Use CUDA graph replay for timed. | 32 |

### Stereo archive

The [`grasp_memory`](planners/stereo/grasp_memory_agent.py) controller estimates object positions from fixed camera calibration and uses scripted hand movements. The repository preserves those results separately and excludes them from the frozen-policy ranking. Access requires `--allow-stereo`.

| Planner | Stage | Slots | Mean peak (episodes) |
| --- | --- | ---: | --- |
| `grasp_memory` | full | 8 | [3.5944 (900)](results/frozen/runs.csv#L109) |
| `grasp_memory` | screen | 8 | [3.2500 (4)](results/frozen/runs.csv#L110) |
| `grasp_memory` | screen | 8 | [3.5556 (36)](results/frozen/runs.csv#L111) |

### Diagnostics

These nine runs used additional tracing or timing instrumentation. They cover 22 episodes in total. Their agent times describe the probes themselves, and their peak counts are excluded from planner comparisons.

| Diagnostic run | Episodes | Mean agent seconds per episode |
| --- | ---: | ---: |
| [`forecast-observation/early-live`](results/frozen/runs.csv#L100) | 6 | 91.03 |
| [`forecast-observation/midpoint`](results/frozen/runs.csv#L101) | 3 | 96.33 |
| [`forecast-observation/timed`](results/frozen/runs.csv#L102) | 3 | 96.10 |
| [`phase-graph-rgb-witness`](results/frozen/runs.csv#L103) | 1 | 87.70 |
| [`phase-graph-rgb-witness-late`](results/frozen/runs.csv#L104) | 1 | 96.30 |
| [`phase-graph-timing/seed-0-eager`](results/frozen/runs.csv#L105) | 2 | 84.95 |
| [`phase-graph-timing/seed-0-graph`](results/frozen/runs.csv#L106) | 2 | 45.95 |
| [`phase-graph-timing/seed-2-eager`](results/frozen/runs.csv#L107) | 2 | 93.15 |
| [`phase-graph-timing/seed-2-graph`](results/frozen/runs.csv#L108) | 2 | 43.15 |

## Reproduction

From the branch root, the commands below check the archives and inspect an example configuration without running the simulator.

```bash
python -m results.continuation.verify
python -m results.frozen.verify
python -m scripts.evaluate --planner midpoint --dry-run
python -m scripts.evaluate --planner continuation --num_candidate 32 --historical --dry-run
```

The reported measurements come from the [early episode archive](results/continuation/episodes.csv) and [later episode archive](results/frozen/episodes.csv). The runners used the course [episode loop](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/evaluate.py#L92-L144) and saved their own records. The archive lacks the three native course JSON files per configuration required for bonus evidence. A new run may produce different scores.

After [setting up the course environment](README.md#setup), the following examples launch **fresh 900-episode evaluations** using [the course report writer](scripts/official.py). Each command writes one native report per seed. Use the same GPU and worker settings for the baseline and the planner, and collect the measurements separately.

```bash
python -m scripts.evaluate --planner goal --num_candidate 16 --official --workers 4 --gpus 0 --out submission/eval
python -m scripts.evaluate --planner midpoint --num_candidate 32 --official --workers 4 --gpus 0 --out submission/eval
```

To evaluate another finalist, replace `midpoint` with `clean_prefix`, `timed`, `antithetic_feedback` or `antithetic`. The evaluator checks for three reports of 300 distinct scenes each. Compute the mean peak and mean agent time over the 900 episode rows of each configuration. Divide the planner's mean agent time by the goal baseline's mean agent time to obtain the grading ratio.
