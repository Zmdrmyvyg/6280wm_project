#!/usr/bin/env bash
# Run the teammate's 900-episode benchmark (cis6280-final-project/dinowm_baseline/
# evaluate_pipeline.py), split over parallel workers. Re-running continues where it stopped.
#
#   PLANNER=policy_only GPUS="0" ./evaluate_pipeline.sh                        # her goal policy alone
#   PLANNER=cem NAME=dinowm_cls WORKERS=16 GPUS="0 1" ./evaluate_pipeline.sh   # her CEM on our DINO-WM
#   PLANNER=base_policy POLICY=base_fm GPUS="0 1" ./evaluate_pipeline.sh       # a plain FM policy alone
#   PLANNER=base_cem POLICY=base_fm NAME=dinowm_cls WORKERS=24 GPUS="0 1" ./evaluate_pipeline.sh  # her CEM on both
#   PLANNER=cem NAME=fourier ...        # NAME=fourier: her own world model (6280wm_project/checkpoints/wm.pt)
#   PLANNER=sqp_tvlqr NAME=fourier ...  # sqp runs with either world model, sqp_tvlqr with hers only
#   PLANNER=rank NAME=dinowm_cls ...    # best of 16 policy samples, with either world model
#   PLANNER=rank64+1 NAME=fourier ...   # best of 64 samples and the previous winner
#   GL=osmesa PLANNER=base_policy ...   # software rendering as in her runs; results in eval_pipeline/osmesa/
#   GOAL=goal_si PLANNER=policy_only ... # a fine-tuned goal policy data/ckpt/$GOAL/policy.pt in place of hers;
#                                        # results in eval_pipeline/$GOAL/. LIMIT=300: the first 300 episodes only
#   PLANNER=policy_only NOISE=0.5 ...    # her goal policy's samples start from noise of std 0.5, also with
#                                        # rank/cem/sqp (results in policy_only_noise0.5/, cem_noise0.5/, ...)
#   PLANNER=policy_only EXECUTE=2 ...    # run 2 blocks of each sample (results in policy_only_execute2/)
#   PLANNER=policy_only STEPS=20 ...     # also GUIDANCE=1.5 (goal guidance), SMOOTH=3 (mean of the last
#                                        # 3 samples' blocks for each step); results in policy_only_steps20/, ...
set -uo pipefail
P=$HOME/Projects/cis6280_dinowm_baseline
D=$P/data
PLANNER=${PLANNER:-cem}
NAME=${NAME:-dinowm_cls}  # cem, base_cem: world model data/ckpt/$NAME/best.pt, or "fourier"
POLICY=${POLICY:-base_fm} # base_policy, base_cem: policy data/ckpt/$POLICY/policy.pt
GOAL=${GOAL:-}            # the other planners: goal policy data/ckpt/$GOAL/policy.pt (default hers)
LIMIT=${LIMIT:-}
NOISE=${NOISE:-}          # policy_only, as written in the folder name (0.5, not .5)
EXECUTE=${EXECUTE:-}
STEPS=${STEPS:-}
GUIDANCE=${GUIDANCE:-}    # as written in the folder name, like NOISE
SMOOTH=${SMOOTH:-}
RUN=$PLANNER${NOISE:+_noise$NOISE}${EXECUTE:+_execute$EXECUTE}${STEPS:+_steps$STEPS}${GUIDANCE:+_guidance$GUIDANCE}${SMOOTH:+_smooth$SMOOTH}
WORKERS=${WORKERS:-16}
GL=${GL:-egl}             # renderer: egl (as the course data and evaluator) or osmesa
read -ra GPUS <<< "${GPUS:-1}"
OUT=$D/eval_pipeline
[ "$GL" = egl ] || OUT=$OUT/$GL
[ -z "$GOAL" ] || OUT=$OUT/$GOAL
POL=()
case $PLANNER in
  base_*) POL=(--policy "$D/ckpt/$POLICY/policy.pt") ;;
  *) [ -z "$GOAL" ] || POL=(--policy "$D/ckpt/$GOAL/policy.pt") ;;
esac
case $PLANNER in
  policy_only) ;;
  base_policy) OUT=$OUT/$POLICY ;;
  base_cem) OUT=$OUT/$POLICY/$NAME ;;
  *) OUT=$OUT/$NAME ;;
esac
WM=(); [ "$NAME" = fourier ] || WM=(--world-model "$D/ckpt/$NAME/best.pt")
mkdir -p "$OUT/logs"
cd "$P/cis6280-final-project"
for i in $(seq 0 $((WORKERS-1))); do
  gpu=${GPUS[$((i % ${#GPUS[@]}))]}
  MUJOCO_GL=$GL PYOPENGL_PLATFORM=$GL MUJOCO_EGL_DEVICE_ID=$gpu CUDA_VISIBLE_DEVICES=$gpu HF_HOME=$D/hf \
    "$D/venv/bin/python" -m dinowm_baseline.evaluate_pipeline --planner "$PLANNER" \
    "${WM[@]}" "${POL[@]}" ${LIMIT:+--limit "$LIMIT"} ${NOISE:+--noise "$NOISE"} ${EXECUTE:+--execute "$EXECUTE"} \
    ${STEPS:+--steps "$STEPS"} ${GUIDANCE:+--guidance "$GUIDANCE"} ${SMOOTH:+--smooth "$SMOOTH"} \
    --pipeline "$P/6280wm_project" --goals "$D/ckpt/goals/goals.npz" \
    --out "$OUT" --shards "$WORKERS" --shard-index "$i" > "$OUT/logs/$RUN.$i.log" 2>&1 &
done
wait
cat "$OUT/$RUN/summary.json"
