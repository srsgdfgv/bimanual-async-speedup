# Bimanual Asynchronous Temporal Resampling (New Direction)

本项目当前已从早期的单时钟几何重采样（Legacy TSR V1，保留于 `tsr/` 与 `experiments/e1_lead/`）转向**双臂异步时间重采样与并行重排（Bimanual Asynchronous Temporal Resampling & Parallel Re-Scheduling）**。

## 为什么转向？

1. **打破单一全局加速时钟假设**：现有加速方法（DemoSpeedup、SAIL、ESPADA、FreeSpeed 等）均假设整台机器人共享同一标量倍率 $s(t)$。但在人类双臂遥操作（如 `sim_insertion_human`）中，存在两类根本瓶颈：
   - **人类认知串行与跨臂相位混乱**：先左后右、中途停顿、左右手抓取时间差平均达 ~2.16s，跨示范相位方差极大；
   - **同动不同相时的熵稀释与保守拖累**：全局联合熵会把“一臂精细抓取 + 另一臂自由运动”稀释成误加速，或为了慢臂拖累快臂。
2. **核心方案**：将双臂分解为独立局部时钟 $(\tau_L(t), \tau_R(t))$，在解耦阶段各自按自身精度需求调速并压缩等待、并行重排，在跨臂协同耦合屏障 $t_{\text{sync}}$ 前同步对齐，再进入双臂精细协同阶段。

## 目录结构（新方向 vs 历史归档）

- `bimanual/`：新方向核心模块
  - `metrics.py`：双臂同步/异步、串行占比、抓取相位统计（统一作用于示范与策略 rollout）
  - `eval_rollout_async.py`：对已有 ACT / DemoSpeedup ckpt 进行 rollout 并采集轨迹
  - `per_arm_entropy.py`：将 DemoSpeedup 全局 14-DoF 熵拆分为 $H_{\text{global}}$ vs $(H_L, H_R)$，量化熵稀释与单臂拖累
  - `parallel_reschedule.py`：因果同步屏障检测、双臂异步并行重排与 MuJoCo 物理回放校验
- `scripts/bimanual/`：可直接从终端运行且带实时进度的入口脚本
- `experiments/EXPERIMENT_LOG.md`：全项目实验总账（阶段演进、实测结果、问题诊断与调整决策）
- `experiments/bimanual_v1/`：新方向诊断报告（[SUMMARY.md](../experiments/bimanual_v1/SUMMARY.md)）与对比图（`plots/`）
- **历史归档（完整保留，不删除）**：[docs/LEGACY_TSR_V1.md](LEGACY_TSR_V1.md)、`tsr/`（V1 几何标签与 `ObjectTracker` / `AlohaScene` 复用）、`adapters/`、`experiments/e1_lead/`

## 终端运行指令（可实时查看进度）

先进入 WSL 并激活环境：

```bash
cd /home/lee/projects/tsresample
source /home/lee/miniconda3/etc/profile.d/conda.sh && conda activate aloha
export PYTHONPATH="$PWD:$PWD/third_party:$PWD/third_party/act"
export MUJOCO_GL=egl
```

### 验证 1：证明示范 & 已有策略存在双臂串行 + 标量熵稀释

```bash
python -u scripts/bimanual/run_v1_diagnostics.py --num_rollouts 20 --num_entropy_eps 10
```

只跑某一部分（例如跳过 rollout 或只跑更多 rollout）：

```bash
python -u scripts/bimanual/run_v1_diagnostics.py --num_rollouts 50 --skip_entropy
python -u scripts/bimanual/run_v1_diagnostics.py --skip_rollouts --num_entropy_eps 50
```

### 验证 2：双臂异步并行重排 + MuJoCo 物理回放验证

先在 10 条上快速冒烟（约数秒）：

```bash
python -u scripts/bimanual/run_v2_parallel_replay.py --max_episodes 10
```

跑全量 50 条（同时测试 `1x` 纯并行重排，以及 `--approach_stride 2` 叠加单臂接近加速，并导出 `reward==4` HDF5）：

```bash
python -u scripts/bimanual/run_v2_parallel_replay.py --max_episodes 50 --high_gain
python -u scripts/bimanual/run_v2_parallel_replay.py --max_episodes 50 --high_gain --approach_stride 2 --export_hdf5 data/sim_insertion_human_async_s2
```

### 选项 1（因果验证）：分臂熵反稀释（全 50 条原始示范，0 回放损失）

1. 生成 50 条逐臂熵与反稀释标签（`labels_budget_matched` / `labels_hdbscan_min` / `labels_hdbscan_union`）并输出 50 条审计表与图：

```bash
python -u scripts/bimanual/build_per_arm_labels.py --num_episodes 50
```

2. 在同一台机器、同一套超参（`chunk_size=25`, `seed=0`, `3000` epoch）下训练同场对照组（原版 14-DoF `/labels` vs `labels_budget_matched`）：

```bash
python -u scripts/bimanual/train_bimanual_speedup.py \
  --dataset_dir data/sim_insertion_human \
  --ckpt_dir data/outputs/bimanual/option1/ckpt_speedup_orig_s0 \
  --task_name sim_insertion_human --policy_class ACT \
  --kl_weight 10 --chunk_size 25 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 --num_epochs 3000 --lr 1e-5 \
  --seed 0 --temporal_agg --speedup

python -u scripts/bimanual/train_bimanual_speedup.py \
  --dataset_dir data/sim_insertion_human \
  --label_npz data/outputs/bimanual/option1/per_arm_labels_50ep.npz \
  --label_key labels_budget_matched \
  --ckpt_dir data/outputs/bimanual/option1/ckpt_bimanual_matched_s0 \
  --task_name sim_insertion_human --policy_class ACT \
  --kl_weight 10 --chunk_size 25 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 --num_epochs 3000 --lr 1e-5 \
  --seed 0 --temporal_agg --speedup
```

3. 同时评测 `policy_best.ckpt` 和 `policy_last.ckpt`（50 rollout，高增益夹爪）：

```bash
python -u scripts/bimanual/eval_bimanual_ckpt.py --ckpt_dir data/outputs/bimanual/option1/ckpt_speedup_orig_s0 --high_gain --num_rollouts 50
python -u scripts/bimanual/eval_bimanual_ckpt.py --ckpt_dir data/outputs/bimanual/option1/ckpt_bimanual_matched_s0 --high_gain --num_rollouts 50
```
