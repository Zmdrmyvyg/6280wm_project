#!/usr/bin/env bash
# Time every agent alone on one GPU: the same three episodes each (the first benchmark scene,
# policy seeds 0, 2, 3), one process at a time. Run it while nothing else of ours uses the GPU.
# `agent_s` in an episode's JSON is the time inside agent.step; --timing splits it into
# encode_s, policy_s and the rest, which is the planner with its world-model queries.
#
#   GPU=1 ./time_planners.sh        # results in data/eval_pipeline/timing/
set -uo pipefail
P=$HOME/Projects/cis6280_dinowm_baseline
D=$P/data
GPU=${GPU:-1}
OUT=$D/eval_pipeline/timing
mkdir -p "$OUT/logs"
cd "$P/cis6280-final-project"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$D/hf

ours() {  # NAME, then evaluate_pipeline arguments
  local name=$1; shift
  "$D/venv/bin/python" -m dinowm_baseline.evaluate_pipeline --timing --limit 3 \
    --pipeline "$P/6280wm_project" --goals "$D/ckpt/goals/goals.npz" --out "$OUT/$name" "$@" \
    > "$OUT/logs/$name.log" 2>&1
}
ours policy_only --planner policy_only
ours rank_fourier --planner rank
ours rank_dinowm --planner rank --world-model "$D/ckpt/dinowm_cls/best.pt"
ours rank32+1_fourier --planner rank32+1
ours rank64+1_fourier --planner rank64+1
ours rank128+1_fourier --planner rank128+1
ours cem_fourier --planner cem
ours cem_dinowm --planner cem --world-model "$D/ckpt/dinowm_cls/best.pt"
ours sqp_fourier --planner sqp
ours sqp_dinowm --planner sqp --world-model "$D/ckpt/dinowm_cls/best.pt"
ours sqp_tvlqr_fourier --planner sqp_tvlqr

# The course's two baselines (its policy and world model) through its own script. The compute
# limit in the grading rules is 3x the agent_s of the second.
course() {  # NAME, then assignment.training.planning.evaluate arguments
  local name=$1; shift
  "$D/venv/bin/python" -m assignment.training.planning.evaluate "$D/ckpt/policy/policy.pt" \
    --world-model "$D/ckpt/jepa/model.pt" --scenes 1 --target-count 4 --horizon 1795 \
    --sample-seeds 0 2 3 --gpus "$GPU" --workers 1 --out-dir "$OUT/$name" "$@" \
    > "$OUT/logs/$name.log" 2>&1
}
course course_policy --configs '{"generate":16,"execute":1}'
course course_planner --kind goal --goals "$D/ckpt/goals/goals.npz" \
  --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}'
