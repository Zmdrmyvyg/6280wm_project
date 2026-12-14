# Continuation campaigns

The [source archive](https://github.com/Helen-Yuan0814/cis6280-planning-experiments/tree/d3ae868dfe9cd6a4c8a550a4073f6c5f7fb66c24/runs/planning) contains the six early campaigns. All used the released course policy, world model and subgoal images. Each score averages the largest supported stack observed in each episode. Only the three rows below cover all 300 validation scenes with policy seeds 0, 2 and 3.

| Fresh proposals | Max plans scored | Peak sum / 900 | Mean peak | Mean final | Mean agent time per episode | Matched compute ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 17 | 1,387 | 1.5411 | 1.2278 | 33.60 s | 1.015× |
| 32 | 33 | 1,567 | 1.7411 | 1.3900 | 51.15 s | 1.560× |
| 128 | 129 | 1,800 | 2.0000 | 1.6056 | 156.12 s | 5.139× |

The original planner ranked fresh policy trajectories alongside the unexecuted suffix of its previous winner. It shifted that suffix by one block, appended a hold action, and allowed at most 15 consecutive reuses. Each decision executed one five-control block.

## Reproduction

Find a trial's `planner` and `fresh_candidates` in [runs.csv](runs.csv). For continuation presets, `--historical` interprets the count as fresh proposals and permits the recorded scaling series. Without that flag the count covers all stages and stays within the 32-plan budget. For the course `goal` baseline, omit the flag. Use the [root evaluation instructions](../../README.md) for environment setup and full or subset selection.

| Trial | CLI arguments for the historical planner |
| --- | --- |
| Original 16 | `--planner continuation --num_candidate 16 --historical` |
| Scaled 32 or 128 | `--planner continuation --num_candidate 32 --historical` or use 128 |
| Four remembered plans plus 32 fresh | `--planner bank_continuation --num_candidate 32 --historical` |
| Two-frame arrival check plus 32 fresh | `--planner continuation_confirmed --num_candidate 32 --historical` |
| RGB veto plus 32 fresh | `--planner rgb_guard_continuation --num_candidate 32 --historical` |

[Presets](../../planners/continuation/presets.json) map the catalog names to classes and options. The older run labels sometimes differ. In campaign 02, `continuation` meant four consecutive reuses and maps to `continuation_short`. The renamed `continuation` preset uses the 15-reuse configuration of all three completed benchmarks. The original campaign 01 ablations now live in separate planner classes so the course agent stays unchanged.

## What each campaign tested

| Campaign | Evidence |
| --- | --- |
| 01 | Three-case screens and 12-case validation of scoring, goal thresholds, rollout clipping, horizon and execution cadence. |
| 02 | Sixteen 24-case searches across continuation, latent metrics, reference matching, recovery and refinement. The baseline stopped at 387 of 900. Three validation arms also ended early. |
| 03 | The 16- and 32-proposal benchmarks above. Both used the same 126 matched baseline cases for timing. |
| 04 | A diverse plan bank and stall-triggered refresh on 36 cases. A separate 24-input BF16 pilot sped up the planner step by 1.035× and missed the 1.15× threshold. |
| 05 | Two consecutive arrivals, a tighter threshold and 64 proposals on 36 cases. None passed the screen. |
| 06 | Clipping, an RGB arrival veto and 128 proposals. On 90 validation cases the RGB veto scored 159 boxes and the larger batch scored 185. The promotion threshold was 164. |

## Verification and compute

Run `python results/continuation/verify.py` from the branch root. It uses only the standard library and checks all 60 runs, recomputes the validation split, verifies imported records against their originals and reconstructs the matched timing ratios.

- [runs.csv](runs.csv) lists run names, coverage, observed metrics, exact historical configuration, timing and source hashes. Rows marked `incomplete` contain only the observations available when execution stopped. Rows marked `complete_subset` cover their requested subset.
- [episodes.csv](episodes.csv) retains 4,805 rows across run memberships. The 32- and 128-proposal benchmarks each imported their own 36 screen and 90 validation rows and simulated 774 further cases. Filtering for empty `reused_from` yields 4,553 distinct executions. Keep all rows when scoring one run.
- [protocol.json](protocol.json) records the scene draws, package versions, hardware, released file hashes and BF16 timing pilot. The `full` split applies to all campaigns requesting 900. For smaller splits use the campaign and phase from the run ID.

Agent milliseconds per block equal 1,000 times summed agent seconds divided by summed five-control block counts, rounding each episode's block count up. Ratios use the same scene and seed pairs for the planner and the fresh goal baseline. Full-run ratios use 126 matched pairs from their own campaign. The baseline measured 93.01 ms per block in campaign 03 and 85.00 ms in campaign 06. Shared GPU use and worker concurrency affect the timings. These archives record processing time without a verified dollar charge.
