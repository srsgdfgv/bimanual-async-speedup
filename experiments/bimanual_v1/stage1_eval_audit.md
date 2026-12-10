# Stage 1：评价口径审计报告（Baseline 34% vs 16%/22% 差异定位与统一口径冻结）

> 冻结配置：[configs/bimanual_eval_config.json](../../configs/bimanual_eval_config.json) | 统一评测入口：[scripts/bimanual/eval_bimanual_ckpt.py](../../scripts/bimanual/eval_bimanual_ckpt.py) | 核心模块：[bimanual/eval_rollout_async.py](../../bimanual/eval_rollout_async.py)

---

## 1. 差异根因定位（已精确定位至单行代码 + 数值混沌放大）

此前同一基线体系出现明显口径分歧：
* Stage 0（本地 RTX 4060 · `imitate_episodes_ablation.py --eval` · `ACT_speedup_ckpt/sim_insertion_human_e3000/policy_last.ckpt`）：**34.0% (17/50)**，Mean Return `422.4`，成功平均步长 `174.5`；
* Stage 2c（5090 · 旧版 `eval_bimanual_ckpt.py` · `data/baseline_speedup_ckpt`）：`policy_best` **16.0% (8/50)**，`policy_last` **22.0% (11/50)**，Mean Return `410.6`，成功平均步长 `186.7`。

### 逐因子隔离实验（同 ckpt、同 `seed=1000`、Rollout 0）

在本地 RTX 4060 上对 `ACT_speedup_ckpt/sim_insertion_human_e3000/policy_last.ckpt` 固定同一初始位姿 `pose0`，逐项替换 `eval_bc` 与旧版 `eval_rollout_async.py` 的每一处差异：

| 对照设置 | 物理接口 | 图像转置 | `temporal_agg` 权重精度 | Rollout 0 结果 | `t=0` 动作差 | `t=5` 动作差 | 全程最大动作差 |
|---|---|---|---|---|---:|---:|---:|
| **REF（原版 `eval_bc`）** | `dm_control.Environment` | `rearrange` | **`float64`** | `max_r=4, len=140, ret=114` | — | — | — |
| TEST B（换物理循环） | 手动 `initialize + step(10)` | `rearrange` | **`float64`** | `max_r=4, len=140, ret=114` | `0.000e+00` | `0.000e+00` | **`0.000e+00`** |
| TEST C（换图像排列） | `dm_control.Environment` | `permute` | **`float64`** | `max_r=4, len=140, ret=114` | `0.000e+00` | `0.000e+00` | **`0.000e+00`** |
| **TEST A（仅改权重精度）** | `dm_control.Environment` | `rearrange` | **`float32`** | **`max_r=4, len=166, ret=186`** | `4.324e-08` | `4.066e-04` | **`1.024e-01`** |
| TEST D（旧版 `eval_rollout_async`） | 手动 `initialize + step(10)` | `permute` | **`float32`** | `max_r=4, len=166, ret=186` | `4.324e-08` | `4.066e-04` | `1.024e-01` |

### 关键结论
1. **代码级根因**：旧版 [eval_rollout_async.py](../../bimanual/eval_rollout_async.py) 第 160 行对 `temporal_agg` 指数权重多做了一次 `.float()`（`float32`），而原版 [imitate_episodes_ablation.py:588](../../third_party/act/imitate_episodes_ablation.py#L588) 保留了 `float64`。在 MuJoCo 接触插孔的混沌动力学 + `uint8` 渲染图像反馈下，`t=0` 仅 **`4.324e-08`** 的动作差异在 `t=1` 放大至 `8.98e-05`，在 `t=5` 放大至 `4.07e-04`，最终导致单条 rollout 彻底分叉。
2. **统计噪声本质**：除了 `float32` 转换外，跨 GPU 架构（RTX 4060 vs RTX 5090）的 `fp32` 矩阵乘微差同样会产生 `~1e-7` 扰动；在 `N=50` rollout 下，`17/50 (34%)` 与 `11/50 (22%)` 处于二项随机抽样波动内（双比例检验 $p \approx 0.18$）。这直接证明：**50 rollouts 统计功效不足，正式对照必须提升至 `N=100` 且所有组别必须在同一台机器、同一评测脚本下配对评测。**
3. **关于 `policy_last.ckpt` 规则的直接推论**：切到统一 `policy_last.ckpt` 后，此前 `bimanual_union` 在 `policy_last` 上仅 `16.0%`（低于同机同脚本基线 `22.0%`），而 `policy_best` 的 `34.0%` 带有验证集早停挑点和并集预算膨胀双重混杂。后续一律以 **`policy_last.ckpt`** 为唯一主指标。

---

## 2. 六项逐项审计核对表

| 核对项 | 审计结果 | 说明 |
|---|---|---|
| 1. Checkpoint 与训练阶段 | **已核清** | Stage 0 Group B `34%` 来自 `ACT_speedup_ckpt/sim_insertion_human_e3000/policy_last.ckpt`（3000 epoch）；阶段 3 所有方案统一由 `train_bimanual_speedup.py` 从头训练 3000 epoch（精确 15,000 次梯度更新），仅主评 `policy_last.ckpt`。 |
| 2. 测试任务与初始位姿序列 | **已一致** | `BOX_POSE` 最大误差 `0.000e+00`；现已在 `eval_rollout_async.py` 中落盘 `init_poses`，确保各方案严格配对校验。 |
| 3. Obs / Action Normalization | **已一致** | 核对 Group B 与 `ckpt_bimanual_union_s0` 的 `dataset_stats.pkl`：`action_mean/std`、`qpos_mean/std` 最大绝对差均为 **`0.000e+00`**（均由 `act_utils.get_norm_stats` 统一生成）。 |
| 4. Action Chunk / 频率 / 步长 | **已一致** | `num_queries=25`, `temporal_agg=True` (`query_frequency=1`), `DT=0.02s`, `opt.timestep=0.002s`, `n_sub=10`（与 `env._n_sub_steps=10` 一致）。 |
| 5. 成功判据 / 超时 / 初始化 | **已一致** | `max_reward=4` 提前终止、`max_timesteps=500`（`transfer_cube` 为 400）、`high_gain=True` XML、初始 `qpos` 与首帧顶视图像素差均为 `0`。 |
| 6. 后处理与动作平滑 | **已修复对齐** | 移除 `eval_rollout_async.py` 中 `exp_w` 的 `.float()`，与原版 `eval_bc` 的 `float64` 权重实现位级一致。 |

---

## 3. 修复后位级一致性验证（10/10 逐条完全复现）

使用修复后的 [eval_bimanual_ckpt.py](../../scripts/bimanual/eval_bimanual_ckpt.py) 在本地 RTX 4060 评测 `ACT_speedup_ckpt/sim_insertion_human_e3000/policy_last.ckpt`（`seed=1000`, `N=10`）：

* Stage 0 `result_policy_last.txt` 前 10 条：
  * `max_rewards = [4, 2, 3, 4, 3, 3, 4, 2, 4, 0]`（4/10 = 40.0%）
  * `returns = [114, 5, 1153, 84, 866, 1129, 199, 19, 223, 0]` → **`Mean return = 379.2`**
* 修复后 `eval_bimanual_ckpt.py` 前 10 条（`data/outputs/bimanual/stage1_audit/eval_bimanual_policy_last_s1000_n10.txt`）：
  * `max_rewards = [4, 2, 3, 4, 3, 3, 4, 2, 4, 0]`（**10/10 完全一致**）
  * **`Mean return = 379.2`**（**精确到小数点后零误差**）

---

## 4. 统一评测配置与集群基线方差测算命令

已冻结配置 [configs/bimanual_eval_config.json](../../configs/bimanual_eval_config.json)（默认 `policy_last.ckpt`, `high_gain=true`, `temporal_agg=true`, `float64`, `num_rollouts=100`, `eval_seed=1000`）。

在 5090 集群上建议先用 5 分钟跑一遍基线的 `N=100` 评测（及可选 3 组评测 seed 方差估计），再启动阶段 3 批处理矩阵：

```bash
# 1. 基线在统一口径下的 N=100 基准与评测方差（5090 约 5 分钟）
for s in 1000 2000 3000; do
  python -u scripts/bimanual/eval_bimanual_ckpt.py \
    --ckpt_dir data/baseline_speedup_ckpt \
    --eval_config configs/bimanual_eval_config.json \
    --num_rollouts 100 --seed $s \
    --out_dir data/outputs/bimanual/stage1_audit \
    --label baseline_s$s
done

# 2. 启动 Stage 3 受控 3-seed 训练 + N=100 policy_last.ckpt 配对评测矩阵
CONDA_ENV=tsr DATASET_DIR=/home/bupt630/lee/datasets/sim_insertion_human \
  bash scripts/bimanual/run_stage3_matrix.sh
```
