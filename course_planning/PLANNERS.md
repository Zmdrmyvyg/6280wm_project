# Planner index

Select a name to open its implementation. Inspect a resolved configuration with `python -m scripts.evaluate --planner NAME --dry-run`.

Slots include remembered plans at the default budget. Trial counts cover all recorded budgets, including screens and unfinished runs. Zero means there is no trial indexed by that exact name. See [early trials](results/continuation/runs.csv) and [later trials](results/frozen/runs.csv) for settings and scores. The [benchmark tables](README.md) distinguish full evaluations.

## Course baselines

| Name and source | Slots | Trials | Design |
| --- | ---: | ---: | --- |
| [`policy_only`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | 1 | 0 | Course policy, one sample and no goal scoring. |
| [`goal`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | 16 | 14 | Course goal planner with terminal distance scoring. |

## Early campaigns

| Name and source | Slots | Trials | Design |
| --- | ---: | ---: | --- |
| [`goal_execute2`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | 16 | 1 | Execute two blocks between baseline replans. |
| [`goal_horizon8`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | 16 | 1 | Score the baseline at an eight-block horizon. |
| [`goal_tau035`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | 16 | 2 | Advance the baseline goal at a gap fraction of 0.35. |
| [`goal_tau050`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | 16 | 2 | Advance the baseline goal at a gap fraction of 0.50. |
| [`goal_denoise20`](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/agent.py) | 16 | 1 | Use 20 denoising steps in the baseline. |
| [`trajectory`](planners/continuation/trajectory.py) | 16 | 2 | Average terminal distance and closest approach. |
| [`ordered`](planners/continuation/trajectory.py) | 16 | 1 | Reward ordered visits to the active and next goals. |
| [`clip`](planners/continuation/trajectory.py) | 16 | 1 | Clip imagined actions to the execution bounds. |
| [`path_score`](planners/continuation/path_score.py) | 16 | 1 | Credit endpoints near the next reference segment. |
| [`metric`](planners/continuation/metric.py) | 16 | 1 | Reweight squared errors by inverse latent scale. |
| [`metric_power2`](planners/continuation/metric.py) | 16 | 1 | Reweight squared errors by inverse latent variance. |
| [`reference`](planners/continuation/reference.py) | 16 | 1 | Use relative distance to the next reference to confirm progress. |
| [`metric_reference`](planners/continuation/metric_reference.py) | 16 | 1 | Combine latent weighting with relative goal advancement. |
| [`recovery`](planners/continuation/recovery.py) | 16 | 1 | Retarget a confirmed closer reference after a stall. |
| [`stagnation`](planners/continuation/stagnation.py) | 16 | 1 | Relax the arrival threshold when visual progress stalls. |
| [`refinement`](planners/continuation/refinement.py) | 24 | 1 | Rescore eight smooth perturbations of promising plans. |
| [`continuation`](planners/continuation/continuation.py) | 17 | 12 | Rescore the shifted winner for up to 15 replans. |
| [`continuation_short`](planners/continuation/continuation.py) | 17 | 1 | Limit reuse to four consecutive replans. |
| [`continuation_medium`](planners/continuation/continuation.py) | 17 | 2 | Limit reuse to eight consecutive replans. |
| [`continuation_confirmed`](planners/continuation/continuation.py) | 17 | 1 | Require two consecutive goal arrivals before advancing. |
| [`continuation_tight`](planners/continuation/continuation.py) | 17 | 1 | Tighten the relative arrival threshold to 0.15. |
| [`continuation_clip`](planners/continuation/continuation.py) | 17 | 1 | Clip actions inside imagined continuation rollouts. |
| [`reference_continuation`](planners/continuation/reference_continuation.py) | 17 | 1 | Use relative advancement with up to 15 consecutive reuses. |
| [`reference_continuation_short`](planners/continuation/reference_continuation.py) | 17 | 1 | Use relative advancement with up to four consecutive reuses. |
| [`metric_continuation`](planners/continuation/metric_continuation.py) | 17 | 1 | Rescore the shifted winner using weighted latent error. |
| [`residual_continuation`](planners/continuation/residual_continuation.py) | 17 | 2 | Reject a shifted winner after high forecast error. |
| [`bank_continuation`](planners/continuation/bank_continuation.py) | 20 | 2 | Keep up to four diverse, age-limited plan suffixes. |
| [`stall_continuation`](planners/continuation/stall_continuation.py) | 17 | 1 | Replace a stalled winner with the best fresh proposal. |
| [`rgb_guard_continuation`](planners/continuation/rgb_guard_continuation.py) | 17 | 2 | Delay advancement on a persistent two-view color conflict. |
| [`precision_continuation`](planners/continuation/precision_continuation.py) | 17 | 0 | Use native CUDA BF16 policy sampling when supported. |

## Frozen models

| Name and source | Slots | Trials | Design |
| --- | ---: | ---: | --- |
| [`midpoint`](planners/frozen/midpoint_policy_agent.py) | 32 | 5 | Use five midpoint integration steps for ten policy calls and rank each path by its closest approach to the subgoal. |
| [`clean_prefix`](planners/frozen/clean_prefix_agent.py) | 32 | 3 | Rank fresh trajectories, hold the best prefixes fixed and resample their suffixes. Choose by mean group cost. |
| [`timed`](planners/frozen/timed_goal_agent.py) | 32 | 3 | Rank independent policy proposals by closest approach and advance after 24 observation blocks without arrival. |
| [`antithetic`](planners/frozen/antithetic_policy_agent.py) | 32 | 3 | Pair each Gaussian policy input with its negative and rank the decoded paths with the timed planner. |
| [`antithetic_feedback`](planners/frozen/antithetic_feedback_agent.py) | 32 | 3 | Pair opposite noise directions and adjust predicted goal distances with recent forecast errors. |
| [`path_cost`](planners/frozen/path_cost_agent.py) | 24 | 1 | Narrow the initial noise and score the closest predicted approach to the active subgoal. |
| [`consensus`](planners/frozen/consensus_agent.py) | 16 | 0 | Choose the policy proposal closest to the mean first block among the four best terminal scores. |
| [`independent`](planners/frozen/elite_noise_agent.py) | 32 | 2 | Sample independent proposals at temperature 0.35 and execute two blocks between replans. |
| [`independent_cold`](planners/frozen/elite_noise_agent.py) | 32 | 1 | Sample independent proposals at temperature 0.20. |
| [`independent_warm`](planners/frozen/elite_noise_agent.py) | 32 | 1 | Sample independent proposals at temperature 0.50. |
| [`independent_step`](planners/frozen/elite_noise_agent.py) | 32 | 1 | Sample independent proposals at temperature 0.35 and replan every block. |
| [`elite_consensus`](planners/frozen/elite_noise_agent.py) | 32 | 1 | Replan every block and select by agreement among the four best path scores. |
| [`elite_noise`](planners/frozen/elite_noise_agent.py) | 32 | 1 | Spend part of the batch refining the initial noises of the best proposals. |
| [`trajectory_continuation`](planners/frozen/trajectory_continuation_agent.py) | 32 | 1 | Keep a suffix of the winning plan while live observations show progress toward the subgoal. |
| [`diffusion_continuation`](planners/frozen/diffusion_continuation.py) | 32 | 0 | Shift the last winner and denoise warm proposals from partway through the flow schedule. |
| [`subgoal_replay`](planners/frozen/subgoal_replay_agent.py) | 24 | 1 | Retrieve paths that previously improved a stalled subgoal in the current episode. |
| [`reference_proposal`](planners/frozen/reference_proposal_agent.py) | 32 | 1 | Condition some proposals on nearby supplied subgoal images after a stall. |
| [`appearance_cost`](planners/frozen/appearance_cost_agent.py) | 32 | 1 | Weight latent errors by how the encoder responds to desaturated subgoal images. |
| [`structured_noise`](planners/frozen/structured_noise_agent.py) | 32 | 1 | Use separate wrist and finger noise scales and correlate neighboring action blocks. |
| [`branching_policy`](planners/frozen/branching_policy_agent.py) | 32 | 1 | Sample suffixes from observations predicted after the best policy prefixes. |
| [`timed_step`](planners/frozen/timed_goal_agent.py) | 32 | 1 | Advance overdue subgoals after 24 observation blocks and replan every block. |
| [`gap_timed_goal`](planners/frozen/gap_timed_goal_agent.py) | 32 | 2 | Give larger jumps between consecutive latent subgoals more time. |
| [`recovery_noise`](planners/frozen/recovery_noise_agent.py) | 32 | 2 | Increase noise for part of the proposal batch when observed progress stalls. |
| [`gap_recovery`](planners/frozen/gap_recovery_agent.py) | 32 | 2 | Combine gap-dependent subgoal timeouts with broader proposals during stalls. |
| [`memory_reconditioning`](planners/frozen/memory_reconditioning_agent.py) | 32 | 1 | Denoise new proposals from successful earlier policy actions under the live observation. |
| [`reachable_goal`](planners/frozen/reachable_goal_agent.py) | 32 | 1 | Check whether the same batch can reach a neighboring subgoal during a stall. |
| [`chroma_goal`](planners/frozen/chroma_goal_agent.py) | 32 | 1 | Discount latent changes that persist when the subgoal images lose their color. |
| [`inverse_guided`](planners/frozen/inverse_guided_agent.py) | 32 | 1 | Use the frozen inverse dynamics head to initialize some first action tokens. |
| [`inverse_guided_late`](planners/frozen/inverse_guided_agent.py) | 32 | 1 | Activate inverse dynamics guidance only after ten blocks on a subgoal. |
| [`inverse_consistency`](planners/frozen/inverse_consistency_agent.py) | 32 | 1 | Penalize disagreement between candidate actions and the inverse predictions for their imagined transitions. |
| [`chroma_arrival`](planners/frozen/chroma_arrival_agent.py) | 32 | 2 | Check color agreement in the frozen encoder before confirming subgoal arrival. |
| [`policy_mode`](planners/frozen/policy_mode_agent.py) | 32 | 1 | Reserve several proposals for low-noise starts, including the deterministic start. |
| [`temporal_noise`](planners/frozen/temporal_noise_agent.py) | 32 | 1 | Shift successful policy noises forward and decode them again from the current observation. |
| [`pyramid`](planners/frozen/timed_goal_agent.py) | 32 | 1 | Run the timed planner with a lag of one between adjacent denoising schedules. |
| [`persistent`](planners/frozen/timed_goal_agent.py) | 32 | 1 | Rank the closest pair of consecutive predicted embeddings against the active subgoal. |
| [`latent_backtrack`](planners/frozen/latent_backtrack_agent.py) | 32 | 1 | Retry a timed-out subgoal when the next one stops improving. |
| [`reference_sensitivity`](planners/frozen/reference_sensitivity_agent.py) | 32 | 1 | Emphasize encoder directions that respond to color and edge changes in the subgoal images. |
| [`gradient_noise`](planners/frozen/gradient_noise_agent.py) | 32 | 2 | Differentiate a short imagined prefix to adjust a subset of policy input noises. |
| [`path_relocalization`](planners/frozen/path_relocalization_agent.py) | 32 | 1 | Align recent observations to the ordered reference sequence before retrying a missed subgoal. |
| [`stall_escape`](planners/frozen/stall_escape_agent.py) | 32 | 1 | Reward paths that leave a recently visited latent region after progress stalls. |
| [`gradient_context`](planners/frozen/gradient_context_agent.py) | 32 | 1 | Use the world model to refine the policy conditioning latent for a few proposals. |
| [`stalled_gradient`](planners/frozen/stalled_gradient_agent.py) | 32 | 1 | Apply gradient guidance to policy noise only during a plateau. |
| [`appearance_connectivity`](planners/frozen/appearance_connectivity_agent.py) | 32 | 1 | Confirm arrival using the visible areas of connected color regions in both RGB views. |
| [`policy_tail_continuation`](planners/frozen/policy_tail_continuation_agent.py) | 32 | 1 | Preserve blocks from the previous winner and generate a new tail with the frozen policy. |
| [`reference_stride`](planners/frozen/reference_stride_agent.py) | 32 | 1 | Visit every second reference image while keeping the first and last subgoals. |
| [`residual_feedback`](planners/frozen/residual_feedback_agent.py) | 32 | 2 | Adjust rollout rankings using forecast bias and reliability measured on executed actions. |
| [`feedback_bias`](planners/frozen/residual_feedback_agent.py) | 32 | 1 | Apply a recent forecast bias correction without changing reliability weights. |
| [`feedback_reliability`](planners/frozen/residual_feedback_agent.py) | 32 | 1 | Reduce the influence of unreliable coordinates without a bias correction. |
| [`directional_feedback`](planners/frozen/directional_feedback_agent.py) | 32 | 1 | Reduce the influence of correlated forecast errors along recent residual directions. |
| [`deadline`](planners/frozen/deadline_agent.py) | 32 | 2 | Penalize lateness relative to the reference interval when ranking mirrored proposals. |
| [`optimism_feedback`](planners/frozen/optimism_feedback_agent.py) | 32 | 1 | Penalize late predicted improvements after repeated shortfalls on executed prefixes. |
| [`grasp_noise_memory`](planners/frozen/grasp_noise_memory_agent.py) | 32 | 1 | Reuse finger noise from earlier policy prefixes that made observed progress. |
| [`low_rank_cem`](planners/frozen/low_rank_cem_agent.py) | 32 | 1 | Fit a low-rank noise distribution to elite proposals and shift it forward at the next replan. |
| [`prefix_support`](planners/frozen/prefix_support_agent.py) | 32 | 1 | Score each executable prefix using outcomes of proposals with similar first blocks. |
| [`flow_effort`](planners/frozen/flow_effort_agent.py) | 32 | 1 | Penalize excessive denoising effort on the blocks that will be executed. |
| [`adaptive_commitment`](planners/frozen/adaptive_commitment_agent.py) | 32 | 1 | Continue a plan for up to four blocks while its forecasts agree with observations. |
| [`terminal_rescue`](planners/frozen/terminal_rescue_agent.py) | 32 | 1 | Offer alternate policy motions after repeated stalls at the final subgoal. |
| [`reference_progress`](planners/frozen/reference_progress_agent.py) | 32 | 1 | Favor paths that advance along the direction of recent reference transitions. |
| [`reference_tube`](planners/frozen/reference_tube_agent.py) | 32 | 1 | Score ordered progress between consecutive reference embeddings. |
| [`reference_library`](planners/frozen/reference_library_agent.py) | 32 | 1 | Sample and replay policy proposals conditioned on reference images from this episode. |
| [`cadence_branch`](planners/frozen/cadence_branch_agent.py) | 32 | 1 | Try a later reference if forecasts show no sustained arrival at the active goal. |
| [`confirmed_anchor`](planners/frozen/confirmed_anchor_agent.py) | 32 | 1 | Temporarily aim for the successor of a recently confirmed reference during a stall. |
| [`action_continuity`](planners/frozen/action_continuity_agent.py) | 32 | 1 | Penalize jumps in the next action while the current plan is making progress. |
| [`discounted_progress`](planners/frozen/discounted_progress_agent.py) | 32 | 1 | Give earlier predicted improvements more weight than later ones. |
| [`checkpoint_metric`](planners/frozen/checkpoint_metric_agent.py) | 32 | 1 | Scale latent distances with statistics from the released checkpoint. |
| [`mixed_solver`](planners/frozen/mixed_solver_agent.py) | 32 | 1 | Split proposals between Euler and midpoint integration with the same policy call count. |
| [`warped_midpoint`](planners/frozen/warped_midpoint_agent.py) | 32 | 1 | Use shorter midpoint intervals during the high-noise part of denoising. |
| [`progress_switch`](planners/frozen/progress_switch_agent.py) | 32 | 1 | Start with conditional prefix ranking and switch to midpoint after confirmed halfway progress. |
| [`midpoint_to_timed`](planners/frozen/midpoint_to_timed_agent.py) | 32 | 1 | Start with midpoint and switch to timed Euler sampling after confirmed halfway progress. |
| [`staged_feedback`](planners/frozen/staged_feedback_agent.py) | 32 | 1 | Start with midpoint, switch to Euler and enable mirrored sampling with feedback late in the episode. |
| [`late_suffix_mirroring`](planners/frozen/late_suffix_mirroring_agent.py) | 32 | 1 | Pair the noise in unexecuted suffixes after a late confirmed arrival. |
| [`forecast_gated_prefix`](planners/frozen/forecast_gated_prefix_agent.py) | 32 | 1 | Test alternate suffixes when forecast errors indicate that the prefixes are distinguishable. |
| [`forecast_handoff`](planners/frozen/forecast_handoff_agent.py) | 32 | 1 | Break ties using agreement with the upcoming blocks of a reliable previous plan. |
| [`warm_suffix`](planners/frozen/warm_suffix_agent.py) | 32 | 1 | Denoise successful plan suffixes again from the current observation. |
| [`early_detour_commitment`](planners/frozen/early_detour_commitment_agent.py) | 32 | 0 | Follow an early detour in a winning trajectory after live observations confirm its forecast. |
| [`executed_prefix_context`](planners/frozen/executed_prefix_context_agent.py) | 32 | 2 | Condition eight proposals on a prior observation and its two executed action blocks. |
| [`executed_prefix_horizon`](planners/frozen/executed_prefix_context_agent.py) | 32 | 2 | Use the same forecast horizon as the executed-history planner with fresh proposals only. |
| [`midpoint_then_clean_prefix`](planners/frozen/midpoint_then_clean_prefix_agent.py) | 32 | 1 | Start with midpoint and switch to conditional prefix ranking after confirmed halfway progress. |
| [`history_then_clean_prefix`](planners/frozen/history_then_clean_prefix_agent.py) | 32 | 0 | Condition some early proposals on executed actions and later switch to conditional prefix ranking. |
| [`history_root_completion`](planners/frozen/history_root_completion_agent.py) | 32 | 0 | Complete promising prefixes from both fresh proposals and proposals conditioned on history. |
| [`wide_opening_clean_prefix`](planners/frozen/wide_opening_clean_prefix_agent.py) | 32 | 0 | Start with 24 fresh paths and eight completions, then split the budget equally. |

## Action diagnostics

| Name and source | Slots | Trials | Design |
| --- | ---: | ---: | --- |
| [`wrist_search`](planners/frozen/wrist_search_agent.py) | 32 | 0 | Test direct wrist corrections around frozen-policy anchors. This diagnostic changes the policy actions. |

## Excluded stereo controllers

| Name and source | Slots | Trials | Design |
| --- | ---: | ---: | --- |
| [`grasp_memory`](planners/stereo/grasp_memory_agent.py) | 8 | 3 | Transfer a policy grasp using calibrated stereo estimates and scripted placement actions. |
| [`rgb_recovery`](planners/stereo/rgb_recovery_agent.py) | 32 | 0 | Use calibrated stereo estimates and scripted actions to recover a stalled grasp. |

## Fixed-shape CUDA variants

| Name and source | Slots | Trials | Design |
| --- | ---: | ---: | --- |
| [`checkpoint_metric_graph`](planners/frozen/single_solver_graph_agent.py) | 32 | 0 | Use CUDA graph replay for checkpoint metric. |
| [`executed_prefix_context_graph`](planners/frozen/executed_prefix_graph_agent.py) | 32 | 0 | Use CUDA graph replay for executed prefix context. |
| [`history_then_clean_prefix_graph`](planners/frozen/history_then_clean_graph_agent.py) | 32 | 0 | Use CUDA graph replay for history then clean prefix. |
| [`late_suffix_mirroring_graph`](planners/frozen/single_solver_graph_agent.py) | 32 | 0 | Use CUDA graph replay for late suffix mirroring. |
| [`midpoint_graph`](planners/frozen/single_solver_graph_agent.py) | 32 | 0 | Use CUDA graph replay for midpoint. |
| [`midpoint_to_timed_graph`](planners/frozen/phase_graph_agent.py) | 32 | 0 | Use CUDA graph replay for midpoint to timed. |
| [`staged_feedback_graph`](planners/frozen/phase_graph_agent.py) | 32 | 0 | Use CUDA graph replay for staged feedback. |
| [`timed_graph`](planners/frozen/single_solver_graph_agent.py) | 32 | 0 | Use CUDA graph replay for timed. |
