# Bimanual Asynchronous Temporal Resampling — 实验结果汇总

> 本报告汇总当前主线（`bimanual/`、`scripts/bimanual/`）的已验证实证结果，完整按时间线与因果链拆解见 [../EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md)。

---

## 1. 四份 ALOHA 示范集的双臂异步量化诊断（各 50 条）

使用 [bimanual/metrics.py](../../bimanual/metrics.py)（活跃阈值 `v > 0.004 rad/step` 或 `|dg| > 0.005`）统一审计：

| 数据集 | 单臂活跃占比 `single_share` | 双臂同动占比 `both` | 抓握时差 `|R_close - L_close|` | 跨示范相位方差 `std(L) / std(R)` |
|---|---|---|---|---|
| `sim_insertion_scripted` | **8.6%** | **73.8%** | **0.34s** (16.9 帧) | **2.5 / 1.4 帧** |
| `sim_insertion_human` | **52.6%** | **32.5%** | **2.16s** | **63.3 / 27.9 帧** |
| `sim_transfer_cube_scripted` | 33.2% | 59.4% | 2.74s | 1.3 / 3.2 帧 |
| `sim_transfer_cube_human` | **56.9%** | **38.1%** | **2.81s** | **36.8 / 32.9 帧** |

- 相比高成功率的 `scripted`，`sim_insertion_human` 单臂串行占比高 **6.1×**，跨示范抓握相位标准差大 **20–25×**；全程 `idle=31.3%`（含末尾平均 `84.6` 帧无效静止）。

---

## 2. 50 条全量逐臂熵拆解与标签质量审计（Option 1）

使用 DemoSpeedup 代理 ACT 将 14-DoF 全局动作熵拆分为左臂 7-DoF ($H_L$) 与右臂 7-DoF ($H_R$)，全量 50 条统计（`smooth_win=11`）：
- `corr(z_L, z_R) = +0.460` | 精密/自由相冲突 `asym = 27.6%` | 左抓窗口稀释 `dil_L = 22.2%` | 右抓窗口稀释 `dil_R = 23.9%` | 单臂精密拖累 `drag_only1 = 37.5%`
- （注：早期前 8 条子集 `ep00–ep07` 均值为 `corr=+0.49`, `asym=24.9%`, `dil_L=48.6%`, `dil_R=10.6%`, `drag=38.7%`）

| 标签方法 | Precision 占比 | 左抓覆盖 `[-30,+15]` | 右抓覆盖 `[-30,+15]` | 插孔段覆盖 | 切换率 `SwitchRate` |
|---|---|---|---|---|---|
| `labels_orig`（DemoSpeedup 14-DoF） | 60.3% | 48.4% | 56.2% | 68.6% | 0.0362 |
| `labels_budget_matched`（分臂等预算） | 60.3% | 48.8% | **63.8%** | 65.9% | **0.0128** |
| `labels_hdbscan_min`（分臂最小 z + HDBSCAN） | 61.8% | 54.1% | 64.1% | 66.7% | 0.0368 |
| `labels_hdbscan_union`（分臂 HDBSCAN 并集） | **75.5%**（膨胀 +15.2pp） | **75.0%** | **81.6%** | **84.5%** | 0.0275 |

![逐臂熵稀释典型案例（50 条审计选例）](plots/per_arm_entropy_dilution_case.png)

![50 条示范关键阶段精密覆盖率与预算守恒对比](plots/per_arm_label_audit_50ep.png)

---

## 3. 因果同步屏障并行重排 + MuJoCo 物理回放校验（`v2.0 → v2.4`）

保持单臂 1× 原速，仅删除跨臂汇合屏障 $t_{\text{sync}}$ 前的真静止等待空洞并右对齐：

| 版本与测试集 | 原始回放成功率 | 并行成功率 | **成功保持率 `P(Par==4\|Orig==4)`** | 平均步长（原 500） | 抓取时差 | 抓取时机波动 `std(L/R)` |
|---|---|---|---|---|---|---|
| `v2.0`（5090 · 50 条 · 高增益） | 60% (30/50) | 44% (22/50) | — | 500 → 380.1 步 | 2.02s → 0.43s | 15.8/30.0 → 25.9/25.3 |
| `v2.3`（5090 · 50 条 · 高增益） | **88%** (44/50) | 66% (33/50) | 75.0% (33/44) | 500 → 403.5 步 | 1.82s → 0.63s | 15.3/30.7 → 28.0/26.8 |
| **`v2.4`**（5090 · 50 条 · 高增益） | **88%** (44/50) | **74%** (37/50) | **84.1% (37/44)** | 500 → 408.5 步 | 1.82s → 1.01s | 15.3/30.7 → 23.7/26.5 |

- 关键物理修复：`v2.1` 修正初始位姿与按序首抓检测（原始 60%→88%）；`v2.3` 加入累计漂移约束 + 平滑过渡 + 屏障前 0.2s 稳态缓冲；`v2.4` 将空手漂移阈值（`0.02 rad`）与持物漂移阈值（`0.005 rad`）解耦，解决左手夹持蓝座等待时的指间滑移。

---

## 4. 37 对同源配对 ACT 闭环对照（`orig_matched` vs `async_s1` — 排除实验）

在 `v2.4` 验证通过的 37 条同源轨迹上训练 ACT（`chunk_size=50`, 3000 epoch, `seed=0`, `high_gain`, 50 rollouts）：

| 组别 | `policy_best` 成功率 | `policy_last` 成功率 | `≥3` (best / last) | 平均成功步长 (best / last) | 双臂同动占比 (best / last) | 抓取时差 (best / last) |
|---|---|---|---|---|---|---|
| `orig_matched`（原速对照） | **18.0%** (9/50) | 12.0% (6/50) | 48% / 48% | 355.7 (7.11s) / 330.0 (6.60s) | 40.1% / 37.9% | 2.07s / 2.00s |
| `async_s1`（`v2.4` 并行） | 14.0% (7/50) | 12.0% (6/50) | 42% / 44% | 356.6 (7.13s) / 329.7 (6.59s) | **48.2% / 44.1%** | **1.41s / 1.31s** |

- **核心诊断**：① 双臂同动率（`40.1%→48.2%`）与抓取同步性（`2.07s→1.41s`）确实提升；② 但 `v2.4` 删掉的 `91.5` 帧中有 **`70.9` 帧（77.5%）是末尾插孔后的无效静止**，屏障前仅省 **`20.5` 帧**，决策步长基本未变（`355.7` vs `356.6`）；③ 开头右对齐补帧将右手高方差传染给了左手，训练集 `std(L)` 从 `15.3` 恶化到 `23.7` 帧。

---

## 5. Option 1 分臂并集标签闭环对比（`baseline_speedup` vs `bimanual_union`）

统一使用 [scripts/bimanual/eval_bimanual_ckpt.py](../../scripts/bimanual/eval_bimanual_ckpt.py) 在 `high_gain=True`, `N=50` rollouts 下评测 `policy_best.ckpt` 与 `policy_last.ckpt`（`chunk_size=25`, `seed=0`, 3000 epoch）：

| 组别 | Ckpt | **成功率 (≥4)** | `≥3` | `≥1` | Mean Return | 平均成功步长 | 单臂占比 / 双臂同动 | 抓取时差 |
|---|---|---|---|---|---|---|---|---|
| `baseline_speedup_ckpt`（原版 14-DoF `/labels`） | `policy_best` | 16.0% (8/50) | 70.0% | 80.0% | 444.5 | **156.0 (3.12s)** | 32.5% / 34.2% | **0.82s** |
| `baseline_speedup_ckpt`（原版 14-DoF `/labels`） | `policy_last` | 22.0% (11/50) | 70.0% | 90.0% | 410.6 | 186.7 (3.73s) | 33.5% / 35.1% | 0.89s |
| `ckpt_bimanual_union_s0`（`labels_hdbscan_union`） | `policy_best` (val `0.0739 @ ep2837`) | **34.0% (17/50)** | 70.0% | 76.0% | 369.5 | 205.9 (4.12s) | 33.1% / **41.8%** | 1.04s |
| `ckpt_bimanual_union_s0`（`labels_hdbscan_union`） | `policy_last` | 16.0% (8/50) | 70.0% | 86.0% | 475.3 | 238.8 (4.78s) | 35.3% / 33.3% | 1.01s |

- **关键结论（并集预算膨胀瓶颈）**：`labels_hdbscan_union` 凭借更充分的抓握与插孔精密覆盖（75.0%/81.6%/84.5%），在 `policy_best` 上将成功率提升至 **34.0%**（对照同评测器下基线 best `16.0%` / last `22.0%`）；但代价是 Precision 预算从 `60.3%` 膨胀至 **`75.5%`**，平均成功时长相应变慢（`4.12s` vs `3.12s/3.73s`），且同次训练 `policy_last` 掉回 `16.0%`。

---

## 6. Stage 1 口径审计、Stage 2 静止臂劫持暴露与 Stage 3 受控 3-Seed 闭环（2026-12-10 定稿）

详见 [stage1_eval_audit.md](stage1_eval_audit.md) 与 [stage2_entropy_audit.md](stage2_entropy_audit.md)，以及汇总图 [fig1_stage_funnel_and_controlled_eval.png](plots/fig1_stage_funnel_and_controlled_eval.png) / [fig2_entropy_regime_and_budget_audit.png](plots/fig2_entropy_regime_and_budget_audit.png)：

1. **Stage 1 口径审计（位级修复 + 冻结 `policy_last.ckpt` + `N=100`）**：
   - 精确定位旧版 `eval_rollout_async.py` 中 `temporal_agg` 权重 `.float()`（`float32` vs 原版 `float64`）产生 `4.324e-8` 初始微差并经 MuJoCo 接触动力学放大至 `1.024e-1`。修复后本地 `N=10` 达成 **10/10 位级一致**（`Mean return = 379.2`）。
   - `baseline_speedup_ckpt` 在 3 个 eval seed（`1000/2000/3000`，各 `N=100`）上取得 **`24% / 23% / 20% = 22.3% ± 1.7%`**（`3.35s`）；`orig_s0` 同权重 `N=100` 拆分显示前 50 条 **`34.0%`** vs 后 50 条 **`20.0%`**（证明 `N=50` 存在 14pp 抽样波动）。
2. **Stage 2 静止臂低熵劫持与严格等有效预算（`PreEndLen = 164.5`）**：
   - 全量 25,000 帧统计显示单臂静止时该臂 `P(z < 0)` 达 **`85.3%–86.5%`**（双臂静止 **`92.3%–100.0%`**），原版 `labels_orig` 有 **`48.4%`** 精密预算耗在两臂静止帧上，朴素 `min(z_L, z_R)` 会被静止臂劫持。
   - 在 `[0, t_end)` 内严格匹配等有效压缩步长（`PreEndLen = 164.5`）时，用长静止门控（`run >= 10`）构建的 `perarm_active_gated` 将 `L_grasp` 提升到 `75.6%`、`BothMov` 提升到 `55.5%`，但零和式地从 `Insertion` 抽走了 `-8.9pp`（`64.1% -> 55.2%`）。
3. **Stage 3 受控 3-Seed × `N=100` 闭环全量矩阵（`policy_last.ckpt`，15,000 updates，样本标准差 `ddof=1`）**：
   - 完整 6 组插孔对照与 5 组跨任务 `sim_transfer_cube_human` 对照详表见 [stage3_full_3seed_results.md](stage3_full_3seed_results.md)。

| 方案（`sim_insertion_human`，配对 `N=100`） | `seed=0` | `seed=1` | `seed=2` | **均值 ± Std (`ddof=1`)** | 平均成功耗时 |
|---|---:|---:|---:|---:|---:|
| `Full ACT (chunk=25 消融)` | 11.0% | 4.0% | 5.0% | `6.7% ± 3.8%` | `7.44s` (`0.93×`) |
| `Full ACT (chunk=50)` | 17.0% | 14.0% | 24.0% | `18.3% ± 5.1%` | `6.90s` (`1.00×`) |
| **`orig`**（14-DoF DemoSpeedup `/labels`） | **27.0%** | **25.0%** | **26.0%** | **`26.0% ± 1.0%`** | **`3.32s` (`2.08×`)** |
| `Kin 无 Lead (lead0)` | 23.0% | 18.0% | 20.0% | `20.3% ± 2.5%` | `3.14s` (`2.20×`) |
| `Kin + Lead40` | 33.0% | 22.0% | 15.0% | `23.3% ± 9.1%` | `3.51s` (`1.97×`) |
| `perarm_active_gated`（7-DoF 活跃门控，等 `PreEndLen`） | 24.0% | 24.0% | 20.0% | `22.7% ± 2.3%` | `3.49s` (`1.98×`) |

- **跨任务 `sim_transfer_cube_human` 补充实测（5 组 × 3-Seed × `N=100`）**：`Full ACT (c50)` `31.3% ± 9.0%` (`6.29s`)、`DemoSpeedup (orig)` `36.3% ± 4.9%` (`3.41s`)、`Kin 无 Lead` **`52.3% ± 19.6%`** (`3.31s`)、`Kin + Lead40` `39.7% ± 14.6%` (`3.89s`)、`perarm_active_gated` **`48.7% ± 14.6%`** (**`3.13s`**)。固定 `N*=40` 在 400 帧移块任务上会将精密占比推高至 `76.5%` 而削弱加速锐度，而在无强末段过冲瓶颈时 `perarm_active_gated` 展现出保护单臂抓握的优势。
- **最终方法论结论**：在单一全局标量时钟 $s(t) \in \{2,4\}$ 约束下，插孔任务上任何等有效预算重打标都是零和博弈——把精密帧挪给单臂抓握会削弱双臂精细插孔覆盖（`-3.3pp`，3/3 seed 负收益）。真正突破瓶颈需跳出固定前瞻与全局标量时钟，转向**策略层分臂独立异步时钟 $(s_L(t), s_R(t))$ 与双腕部相机局部观测解耦**。
