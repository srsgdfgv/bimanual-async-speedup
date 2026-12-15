# Bimanual Asynchronous Temporal Resampling & Parallel Re-Scheduling (中文说明)

> **[English README](../README.md)** | **[Project Showcase Page](https://srsgdfgv.github.io/bimanual-async-speedup/)**
>
> **研究主线（Mainline）**：面向人类双臂遥操作模仿学习的**双臂异步时钟 $(\tau_L(t), \tau_R(t))$、因果同步屏障并行重排与分臂熵反稀释**（`bimanual/`、`scripts/bimanual/`、`experiments/bimanual_v1/`）。  
> 详细实验演进见 [experiments/EXPERIMENT_LOG.md](../experiments/EXPERIMENT_LOG.md)，阶段汇总报告与图表见 [experiments/bimanual_v1/SUMMARY.md](../experiments/bimanual_v1/SUMMARY.md)。  
> 原有的单时钟交互几何重采样（**Legacy TSR V1**：`tsr/`、`adapters/`、`experiments/e1_lead/`、[docs/LEGACY_TSR_V1.md](LEGACY_TSR_V1.md)）完整保留作为基线工具归档（其中 `tsr/` 的物体追踪与 FK 模块亦被 `bimanual/parallel_reschedule.py` 复用）。

---

## 核心动机与主要发现

现有轨迹加速方法（DemoSpeedup、SAIL、ESPADA 等）均默认**整台机器人共享同一标量倍率 $s(t)$**。在 ALOHA 人类双臂遥操作中，这一假设存在两类结构性瓶颈：

1. **认知串行与高相位方差**：`sim_insertion_human` 存在 **52.6%** 的单臂串行占比（`scripted` 仅 8.6%）、平均 **2.16s** 左右手抓取时差，以及高达 **63.3 / 27.9 帧** 的跨示范抓握波动（`scripted` 仅 2.5 / 1.4 帧）。
2. **全局 14-DoF 熵稀释与静止臂低熵劫持**：将左右臂 7-DoF 联合计算动作熵时，一臂精细抓握常被另一臂自由运送稀释（`corr(z_L, z_R) = +0.460`，`27.6%` 时间步两臂精密需求相反，`37.5%` 全局精密帧仅单臂运动）；但 Stage 2 严格离线审计进一步揭示，原版 `labels_orig` 有 **`48.4%`** 精密预算耗在两臂静止帧上，而单标量等有效预算重分配（`PreEndLen=164.5`）会零和偷走插孔段预算（`64.1% -> 55.2%`），导致 3-seed 受控闭环反降 `-3.3pp`。

### 当前关键实证摘要

| 模块 / 实验 | 核心设置 | 关键实测结论 | 详表链接 |
|---|---|---|---|
| **双臂异步诊断** | 4 份 ALOHA 数据集（各 50 条） | `human` 单臂串行 `52.6%`（6.1× 于 scripted）；`idle=31.3%` | [SUMMARY.md](../experiments/bimanual_v1/SUMMARY.md) |
| **因果屏障并行重排** | `v2.0→v2.4`，1× 原速，MuJoCo 校验 | 空手/持物静止阈值解耦（`0.02` vs `0.005 rad`），物理保持率 **`84.1%` (37/44)** | [SUMMARY.md](../experiments/bimanual_v1/SUMMARY.md) |
| **37 对配对 ACT 对照** | `orig_matched` vs `async_s1`（1×） | 同动率升 `40.1%→48.2%`，但 70.9/91.5 帧为末尾无效裁剪且右对齐传染左手方差（`18% vs 14%`） | [SUMMARY.md](../experiments/bimanual_v1/SUMMARY.md) |
| **Stage 1 评测口径审计** | 同 ckpt/同 pose0 逐因子隔离 + 3-eval-seed (`N=100`) | 定位 `float32` vs `float64` 权重微差（`4.3e-8`）经 MuJoCo 放大分叉；修复后 10/10 精确复现（`379.2`）；冻结 `policy_last.ckpt` | [stage1_eval_audit.md](../experiments/bimanual_v1/stage1_eval_audit.md) |
| **Stage 2 分臂熵审计** | 50 条（25,000 帧）物理区间拆解 | 暴露“静止臂低熵劫持”（`85–100% < 0`）与 `48.4%` 静止预算浪费；确立 `PreEndLen=164.5` 等有效预算基准 | [stage2_entropy_audit.md](../experiments/bimanual_v1/stage2_entropy_audit.md) |
| **Stage 3 受控 3-Seed 全量矩阵** | `policy_last.ckpt` · `N=100` · `ddof=1` · 双任务 | `insertion`：`orig 26.0%±1.0%` vs `perarm 22.7%±2.3%` vs `Kin+Lead40 23.3%±9.1%`；跨任务 `transfer_cube`：`Kin0 52.3%±19.6%`、`perarm 48.7%±14.6%`（`3.13s`）超越 `orig 36.3%±4.9%` | [stage3_full_3seed_results.md](../experiments/bimanual_v1/stage3_full_3seed_results.md) |

---

## 快速开始（主线复现）

详细运行参数见 [docs/BIMANUAL_ASYNC.md](BIMANUAL_ASYNC.md)，环境配置见 [docs/SETUP_LAB.md](SETUP_LAB.md)。

```bash
conda env create -f environment.yml && conda activate tsresample
export PYTHONPATH="$PWD:$PWD/third_party:$PWD/third_party/act"
export MUJOCO_GL=egl

bash scripts/link_data.sh /path/to/aloha/data   # 软链数据集到 data/（只读不入库）

# 1. Stage 2 离线熵指标与等有效预算控制消融
python -u scripts/bimanual/run_stage2_audit.py

# 2. 统一口径（policy_last.ckpt, float64, N=100）闭环评测
python -u scripts/bimanual/eval_bimanual_ckpt.py \
  --ckpt_dir data/baseline_speedup_ckpt \
  --eval_config configs/bimanual_eval_config.json \
  --num_rollouts 100 --seed 1000

# 3. 3-Seed 受控训练与配对评测矩阵
bash scripts/bimanual/run_stage3_matrix.sh
```
