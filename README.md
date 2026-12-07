# Bimanual Asynchronous Temporal Resampling & Parallel Re-Scheduling

> **研究主线（Mainline）**：面向人类双臂遥操作模仿学习的**双臂异步时钟 $(\tau_L(t), \tau_R(t))$、因果同步屏障并行重排与分臂熵反稀释**（`bimanual/`、`scripts/bimanual/`、`experiments/bimanual_v1/`）。  
> 详细实验演进见 [experiments/EXPERIMENT_LOG.md](experiments/EXPERIMENT_LOG.md)，阶段汇总报告与图表见 [experiments/bimanual_v1/SUMMARY.md](experiments/bimanual_v1/SUMMARY.md)。  
> 原有的单时钟交互几何重采样（**Legacy TSR V1**：`tsr/`、`adapters/`、`experiments/e1_lead/`、[docs/LEGACY_TSR_V1.md](docs/LEGACY_TSR_V1.md)）完整保留作为基线工具归档（其中 `tsr/` 的物体追踪与 FK 模块亦被 `bimanual/parallel_reschedule.py` 复用）。

---

## 核心动机与主要发现

现有轨迹加速方法（DemoSpeedup、SAIL、ESPADA 等）均默认**整台机器人共享同一标量倍率 $s(t)$**。在 ALOHA 人类双臂遥操作中，这一假设存在两类结构性瓶颈：

1. **认知串行与高相位方差**：`sim_insertion_human` 存在 **52.6%** 的单臂串行占比（`scripted` 仅 8.6%）、平均 **2.16s** 左右手抓取时差，以及高达 **63.3 / 27.9 帧** 的跨示范抓握波动（`scripted` 仅 2.5 / 1.4 帧）。
2. **全局 14-DoF 熵稀释与单臂拖累**：将左右臂 7-DoF 联合计算动作熵时，一臂精细抓握常被另一臂自由运送稀释；全量 50 条审计下 `corr(z_L, z_R) = +0.460`，近 **27.6%** 时间步两臂精密需求相反，并有 **37.5%** 的全局精密帧实际仅单臂运动。

### 当前关键实证摘要

| 模块 / 实验 | 核心设置 | 关键实测结论 | 详表链接 |
|---|---|---|---|
| **双臂异步诊断** | 4 份 ALOHA 数据集（各 50 条） | `human` 单臂串行 `52.6%`（6.1× 于 scripted）；`idle=31.3%` | [SUMMARY.md](experiments/bimanual_v1/SUMMARY.md#1-四份-aloha-示范集的双臂异步量化诊断各-50-条) |
| **因果屏障并行重排** | `v2.0→v2.4`，1× 原速，MuJoCo 校验 | 空手/持物静止阈值解耦（`0.02` vs `0.005 rad`），物理保持率 **`84.1%` (37/44)** | [SUMMARY.md](experiments/bimanual_v1/SUMMARY.md#3-因果同步屏障并行重排--mujoco-物理回放校验v20--v24) |
| **37 对配对 ACT 对照** | `orig_matched` vs `async_s1`（1×） | 同动率升 `40.1%→48.2%`，但 70.9/91.5 帧为末尾无效裁剪且右对齐传染左手方差（`18% vs 14%`） | [SUMMARY.md](experiments/bimanual_v1/SUMMARY.md#4-37-对同源配对-act-闭环对照orig_matched-vs-async_s1--排除实验) |
| **分臂熵反稀释 (Option 1)** | 50 条审计 + 并集标签闭环（N=50） | `policy_best` 达 **`34.0%`**（基线同评测 `16.0%`/`22.0%`），暴露并集预算膨胀（Prec `60.3%→75.5%`） | [SUMMARY.md](experiments/bimanual_v1/SUMMARY.md#5-option-1-分臂并集标签闭环对比baseline_speedup-vs-bimanual_union) |

---

## 仓库结构

```text
bimanual/                 # [主线] 双臂异步核心模块
  metrics.py              #   双臂活跃掩码、单臂串行占比、抓握帧检测与统一统计
  eval_rollout_async.py   #   ACT / DemoSpeedup checkpoint 闭环 rollout 与异步指标采集
  per_arm_entropy.py      #   14-DoF 全局熵拆解为 (H_L, H_R)，量化熵稀释与单臂拖累
  parallel_reschedule.py  #   因果同步屏障、空/持物阈值解耦重排与 MuJoCo 物理校验（复用 tsr/）
scripts/bimanual/         # [主线] 诊断、物理重排、分臂打标、训练与评测脚本
experiments/
  EXPERIMENT_LOG.md       # 全项目演进总账（Stage 0 -> Stage 1 止损 -> Stage 2 -> Stage 3）
  bimanual_v1/            # 主线实验汇总报告（SUMMARY.md）与审计图（plots/）
  e1_lead/                # Legacy V1：Precision Lead 扫描与混杂排查归档

third_party/
  act/                    # vendored ACT + ALOHA MuJoCo 环境（含高/低增益 XML）
  kin_seg/                # 运动学分段 baseline（内存打标）

tsr/                      # [归档/工具] Legacy TSR V1（object_pipeline & fk_keypoints 被主线复用）
adapters/                 # [归档] Legacy V1 keep_idx -> ACT regrid 适配器
sim_tools/                # [归档] Legacy V1 物体位姿跟踪脚本
configs/                  # 任务交互图与默认超参配置
docs/
  BIMANUAL_ASYNC.md       # 双臂异步方向完整命令手册
  ROADMAP.md              # 当前阶段与下一步路线图
  SETUP_LAB.md            # 环境部署与集群复现说明
  LEGACY_TSR_V1.md        # Legacy V1 设计细节与实验复盘归档（原 1.md）
```

---

## 快速开始（主线复现）

详细运行参数与 Option 1 训练指令见 [docs/BIMANUAL_ASYNC.md](docs/BIMANUAL_ASYNC.md)，环境配置见 [docs/SETUP_LAB.md](docs/SETUP_LAB.md)。

```bash
conda env create -f environment.yml && conda activate tsresample
export PYTHONPATH="$PWD:$PWD/third_party:$PWD/third_party/act"
export MUJOCO_GL=egl

bash scripts/link_data.sh /path/to/aloha/data   # 软链数据集到 data/（只读不入库）

# 1. 双臂异步诊断 + 分臂熵拆解
python -u scripts/bimanual/run_v1_diagnostics.py --num_rollouts 20 --num_entropy_eps 50

# 2. 因果屏障并行重排 + MuJoCo 物理回放校验（v2.4 持物安全版）
python -u scripts/bimanual/run_v2_parallel_replay.py --max_episodes 50 --high_gain

# 3. 50 条逐臂熵反稀释标签构建与审计出图
python -u scripts/bimanual/build_per_arm_labels.py --num_episodes 50
```

---

## 历史归档：Legacy TSR V1（单时钟交互几何重采样）

- 早期基于交互图（`free / contact / event`）的连续重采样基线与 Lead 扫描工具完整保留在 `tsr/`、`adapters/`、`scripts/` 与 `experiments/e1_lead/`。
- 关于 Legacy V1 为何在 `regrid` 协议下掉点（观测饥饿、步长切换率飙升、提前 `weld` 锁死）以及转向双臂异步的完整复盘，见 [docs/LEGACY_TSR_V1.md](docs/LEGACY_TSR_V1.md) 与 [experiments/EXPERIMENT_LOG.md](experiments/EXPERIMENT_LOG.md)。

---

## 引用与致谢

若使用本仓库中的 ALOHA 仿真环境或 DemoSpeedup / ACT 基线代码，请同时引用原论文与官方仓库。第三方组件许可证与说明见 [NOTICE.md](NOTICE.md) 和 [third_party/VENDOR.md](third_party/VENDOR.md)。
