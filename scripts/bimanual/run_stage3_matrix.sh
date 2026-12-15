#!/usr/bin/env bash
# Stage 3 controlled 3-seed training + unified policy_last.ckpt N=100 paired evaluation matrix.
#
# All schemes share:
#   - identical ACT architecture (hidden_dim=512, dim_feedforward=3200, kl_weight=10)
#   - identical gradient updates (3000 epochs x 5 batches/epoch = 15,000 updates on 40 train eps)
#   - identical 40/10 train/val split (fixed set_seed(1) before load_data)
#   - identical frozen eval protocol (configs/bimanual_eval_config.json: policy_last.ckpt, high_gain, N=100, seed=1000)
#   - chunk_size=25 for speedup schemes; fullact uses chunk_size=50 (matches original ACT)
#
# Usage:
#   CONDA_ENV=tsr DATASET_DIR=/path/to/sim_insertion_human bash scripts/bimanual/run_stage3_matrix.sh
#   TASK_NAME=sim_transfer_cube_human SCHEMES="fullact kin_lead0" SEEDS="0 1 2" bash scripts/bimanual/run_stage3_matrix.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-aloha}"
for c in "$HOME/miniforge3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh"; do
  if [ -f "$c" ]; then
    source "$c"
    break
  fi
done
conda activate "$CONDA_ENV"

export PYTHONPATH="$ROOT:$ROOT/third_party:$ROOT/third_party/act:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export TSR_NO_RESUME=1

DATASET_DIR="${DATASET_DIR:-$ROOT/data/sim_insertion_human}"
TASK_NAME="${TASK_NAME:-sim_insertion_human}"
LABEL_NPZ="${LABEL_NPZ:-$ROOT/data/outputs/bimanual/option1/per_arm_labels_50ep.npz}"
OUT_ROOT="${OUT_ROOT:-$ROOT/data/outputs/bimanual/stage3_matrix}"
EVAL_CONFIG="${EVAL_CONFIG:-$ROOT/configs/bimanual_eval_config.json}"
NUM_ROLLOUTS="${NUM_ROLLOUTS:-100}"
EVAL_SEED="${EVAL_SEED:-1000}"

# Default 4-scheme Stage 3 matrix (after Stage 2 idle-hijacking finding):
#   orig                : DemoSpeedup 14-DoF /labels
#   budget_matched      : naive min(z_L, z_R) equal total budget
#   global_idle_gated   : 14-DoF z_global + long-idle exclusion
#   perarm_active_gated : 7-DoF active-arm gated + long-idle exclusion
# Extra schemes: fullact (plain ACT, no --speedup, chunk=50); kin_lead0 / kin_lead40
SCHEMES="${SCHEMES:-orig perarm_active_gated global_idle_gated budget_matched}"
SEEDS="${SEEDS:-0 1 2}"

mkdir -p "$OUT_ROOT/logs"

for scheme in $SCHEMES; do
  for seed in $SEEDS; do
    ckpt_dir="$OUT_ROOT/ckpt_${scheme}_s${seed}"
    train_log="$OUT_ROOT/logs/train_${scheme}_s${seed}.log"
    eval_log="$OUT_ROOT/logs/eval_${scheme}_s${seed}_n${NUM_ROLLOUTS}.log"

    if [ ! -s "$ckpt_dir/policy_last.ckpt" ]; then
      echo "=== [TRAIN] scheme=${scheme} seed=${seed} task=${TASK_NAME} ($(date)) ==="
      label_args=()
      speed_args=(--speedup)
      chunk=25
      if [ "$scheme" = "fullact" ]; then
        speed_args=()
        chunk=50
      elif [ "$scheme" != "orig" ]; then
        label_args=(--label_npz "$LABEL_NPZ" --label_key "labels_${scheme}")
      fi
      python -u scripts/bimanual/train_bimanual_speedup.py \
        --dataset_dir "$DATASET_DIR" \
        "${label_args[@]}" \
        --ckpt_dir "$ckpt_dir" \
        --task_name "$TASK_NAME" --policy_class ACT \
        --kl_weight 10 --chunk_size "$chunk" --hidden_dim 512 \
        --batch_size 8 --dim_feedforward 3200 --num_epochs 3000 --lr 1e-5 \
        --seed "$seed" --temporal_agg "${speed_args[@]}" \
        2>&1 | tee "$train_log"
    else
      echo "=== [SKIP TRAIN] exists $ckpt_dir/policy_last.ckpt ==="
    fi

    echo "=== [EVAL policy_last.ckpt] scheme=${scheme} seed=${seed} task=${TASK_NAME} N=${NUM_ROLLOUTS} ($(date)) ==="
    python -u scripts/bimanual/eval_bimanual_ckpt.py \
      --ckpt_dir "$ckpt_dir" \
      --eval_config "$EVAL_CONFIG" \
      --task_name "$TASK_NAME" \
      --ckpt_names policy_last.ckpt \
      --num_rollouts "$NUM_ROLLOUTS" \
      --seed "$EVAL_SEED" \
      --label "${scheme}_s${seed}" \
      2>&1 | tee "$eval_log"

    if [ "${PRUNE_CKPT:-0}" = "1" ]; then
      rm -f "$ckpt_dir"/policy_best.ckpt "$ckpt_dir"/policy_epoch_*.ckpt
    fi
  done
done

echo "=== STAGE 3 MATRIX COMPLETE ($(date)) ==="
