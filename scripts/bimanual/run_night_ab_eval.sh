#!/usr/bin/env bash
# Overnight: train A (orig_matched) -> train B (async_s1) -> eval both.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tsr
export PYTHONPATH="$ROOT:$ROOT/third_party:$ROOT/third_party/act:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
mkdir -p data/outputs/bimanual

rm -rf data/outputs/bimanual/ckpt_orig_matched_s0 \
       data/outputs/bimanual/ckpt_async_s1_s0

echo "== A orig_matched $(date) =="
python -u scripts/bimanual/train_bimanual_act.py \
  --dataset_dir data/sim_insertion_human_orig_matched \
  --task_name sim_insertion_human \
  --ckpt_dir data/outputs/bimanual/ckpt_orig_matched_s0 \
  --policy_class ACT --kl_weight 10 --chunk_size 50 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 --num_epochs 3000 --lr 1e-5 \
  --seed 0 --temporal_agg \
  2>&1 | tee data/outputs/bimanual/train_orig_matched_s0.log

echo "== B async_s1 $(date) =="
python -u scripts/bimanual/train_bimanual_act.py \
  --dataset_dir data/sim_insertion_human_async_s1 \
  --task_name sim_insertion_human \
  --ckpt_dir data/outputs/bimanual/ckpt_async_s1_s0 \
  --policy_class ACT --kl_weight 10 --chunk_size 50 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 --num_epochs 3000 --lr 1e-5 \
  --seed 0 --temporal_agg \
  2>&1 | tee data/outputs/bimanual/train_async_s1_s0.log

echo "== eval orig $(date) =="
python -u scripts/bimanual/eval_bimanual_ckpt.py \
  --ckpt_dir data/outputs/bimanual/ckpt_orig_matched_s0 \
  --num_rollouts 50 --high_gain \
  2>&1 | tee data/outputs/bimanual/eval_orig_matched_s0.log

echo "== eval async $(date) =="
python -u scripts/bimanual/eval_bimanual_ckpt.py \
  --ckpt_dir data/outputs/bimanual/ckpt_async_s1_s0 \
  --num_rollouts 50 --high_gain \
  2>&1 | tee data/outputs/bimanual/eval_async_s1_s0.log

echo DONE "$(date)"
