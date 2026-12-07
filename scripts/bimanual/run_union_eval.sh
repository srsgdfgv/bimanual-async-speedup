#!/usr/bin/env bash
# 评测：分臂熵并集版（policy_best/last）+ 旧 DemoSpeedup 基线（policy_best/last）。
# 训练需先完成（ckpt_bimanual_union_s0 下须有 policy_best.ckpt 与 policy_last.ckpt）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tsr
export PYTHONPATH="$ROOT:$ROOT/third_party:$ROOT/third_party/act:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

UNION_CKPT=data/outputs/bimanual/option1/ckpt_bimanual_union_s0
BASE_CKPT=data/baseline_speedup_ckpt
LOG_DIR=data/outputs/bimanual/option1/logs
mkdir -p "$LOG_DIR"

for f in "$UNION_CKPT/policy_best.ckpt" "$UNION_CKPT/policy_last.ckpt" \
         "$BASE_CKPT/policy_best.ckpt" "$BASE_CKPT/policy_last.ckpt" \
         "$BASE_CKPT/dataset_stats.pkl"; do
  if [ ! -s "$f" ]; then
    echo "缺少或为空: $f" >&2
    exit 1
  fi
done

echo "== eval union $(date) =="
python -u scripts/bimanual/eval_bimanual_ckpt.py \
  --ckpt_dir "$UNION_CKPT" \
  --high_gain --num_rollouts 50 \
  2>&1 | tee "$LOG_DIR/eval_union_s0.log"

echo "== eval baseline $(date) =="
python -u scripts/bimanual/eval_bimanual_ckpt.py \
  --ckpt_dir "$BASE_CKPT" \
  --high_gain --num_rollouts 50 \
  2>&1 | tee "$LOG_DIR/eval_baseline_speedup.log"

echo "ALL_DONE $(date)"
