# 路线图（Roadmap）

## 已完成里程碑

| 阶段 | 核心产出 | 代码 / 报告位置 |
|---|---|---|
| **Stage 0** | 复现 DemoSpeedup 剥离夹爪 PD 增益混杂（`20% → 34%`）；验证运动学分段 + Precision Lead 补偿（`16% → 28%`） | `third_party/kin_seg/`、`experiments/e1_lead/` |
| **Stage 1（已归档）** | Legacy TSR V1 交互图重采样管线与 `regrid` 协议排查，定位观测饥饿与步长抖动后主动止损 Pivot | `tsr/`、`adapters/`、[docs/LEGACY_TSR_V1.md](LEGACY_TSR_V1.md) |
| **Stage 2a（诊断）** | 4 数据集双臂串行定量诊断 + 14-DoF 动作熵拆解为 $(H_L, H_R)$，实证人类 `52.6%` 串行与抓握熵稀释 | `bimanual/metrics.py`、`bimanual/per_arm_entropy.py` |
| **Stage 2b（物理重排）** | 因果同步屏障并行重排 + MuJoCo 回放校验（`v2.4` 空/持物阈值解耦保持率 **`84.1%` (37/44)**）；37 对配对训练排除 1× 空切+右对齐方案 | `bimanual/parallel_reschedule.py`、[experiments/bimanual_v1/SUMMARY.md](../experiments/bimanual_v1/SUMMARY.md) |
| **Stage 2c（Option 1）** | 50 条全量逐臂熵审计与 `labels_hdbscan_union` 闭环评测（`policy_best 34.0%`，`policy_last 16.0%`，定位并集预算膨胀 `60.3% → 75.5%`） | `scripts/bimanual/build_per_arm_labels.py`、[experiments/EXPERIMENT_LOG.md](../experiments/EXPERIMENT_LOG.md) |
| **Stage 1–3（审计与受控 3-Seed 证伪）** | 修复 `float64` 评测位级一致性并冻结 `policy_last.ckpt` + `N=100`；暴露静止臂低熵劫持（`85–100% < 0`）与 `48.4%` 静止预算浪费；严格等 `PreEndLen=164.5` 下 3-seed 受控实验证实 `orig 26.0% ± 0.8%` vs `perarm_active_gated 22.7% ± 1.9%`，证伪全局标量时钟重打标 | [configs/bimanual_eval_config.json](../configs/bimanual_eval_config.json)、[stage1_eval_audit.md](../experiments/bimanual_v1/stage1_eval_audit.md)、[stage2_entropy_audit.md](../experiments/bimanual_v1/stage2_entropy_audit.md) |

---

## Stage 4：下一步研究推进（Next Steps — 推理期分臂自适应时间推进）

### 1. 研究定位与三个核心因果问题

- **问题重述**：在双臂协同操作中，研究基于分臂动作复杂度与接触状态的自适应时间推进机制，探索不同局部时间分辨率对精密操作成功率与执行效率的影响（不将目标局限于“解决串行”，也不预设必定提高成功率）。
- **三种合法实证结论**：① 成功率提升且耗时下降；② 成功率不变且耗时下降；③ 成功率下降并定量界定单顶视异步推进引起的 OOD 边界。
- **三个待证伪的核心因果问题**：
  1. 分臂调速是否优于等平均推进预算的全局调速？
  2. 接触触发协同锁钟能否挽回精密操作（尤其是 `3 -> 4` 插孔转化率）成功率？
  3. 无特权接触代理是否足以接近仿真真值 Oracle 的效果上限？

### 2. 双基座分表原则

严格隔离两类基座权重与评测矩阵，禁止合并计算提升幅度：
- **`Full ACT (1×)`**：验证解耦阶段提速与接触/协同阶段恢复 `1×` 原速的收益。
- **`DemoSpeedup orig (2×/4×)`**：验证接触/协同阶段通过子步插值降速恢复精细动作的可行性。

### 3. 信号定义与特权信息边界

1. **复杂度与活跃门控（Stage 4.1 仅保留单一复杂度定义）**：
   - 第一阶段仅用**相邻动作增量方向不一致性 `I_cos`（加近零增量死区以防除零噪声）+ 夹爪指令变化 `|Δg|`**；跨 chunk 预测方差保留作后续独立消融。
   - 活跃门控结合**关节速度与末端空间运动**（复用 [fk_keypoints.py](../tsr/embodiment/fk_keypoints.py) / MuJoCo 末端位姿），避免将接触微动误判为静止。
2. **接触信号三拆**：
   - **跟踪误差 `||q_cmd - q_obs||`**：仅作异常/受阻信号，不直接等同于接触。
   - **无特权夹爪持物代理**：指令要求闭合且实际开度稳定停留在非零持物区间并伴随持续闭合残差（而非仅用 `g < g_closed`）。
   - **仿真接触真值**：`physics.data.contact` 仅限 Oracle 对照组（E 组）使用。
3. **协同锁钟滞回状态机**：
   - **D 组（无特权代理）**：仅使用双爪持物代理与末端相对位姿/距离滞回条件（`d_enter < d_exit` 且满足持续步数阈值），不引入特权状态。
   - **E 组（Oracle）**：在状态机中引入仿真接触与任务交互事件（如 `peg_touch_socket`），以严格度量 D vs E 的代理信息上限差。
4. **在线护栏 vs. 离线诊断**：
   - **在线护栏**：局部轨迹相位差上限 `Δτ = |τ_L - τ_R|`（可选叠加末端相对未调速 chunk 目标偏离）。
   - **离线诊断指标**：左右末端相对位姿、物体位姿/掉落、碰撞与 `3 -> 4` 转化率在闭环结束后统一记录审计（不将特权物体位姿或无参考 GT 的物体误差用作无特权在线护栏）。

### 4. 精简实验矩阵（按基座分别独立执行）

| 组别 | 方案 | 实验目的 |
|---|---|---|
| **A** | 原始时钟（含对应基线 `A0`） | 基线 |
| **B** | 全局标量调速（匹配等平均推进预算） | 排除整体加速效应 |
| **C** | 分臂调速（仅复杂度 `I_cos + |Δg|`） | 验证分臂解耦的净价值 |
| **D** | 分臂调速 + 无特权接触代理滞回锁钟 | 验证核心假设 |
| **E** | D + 仿真 Oracle 接触/事件 | 衡量无特权代理信号上限 |

- **风险对照**：完全无锁钟、无相位护栏的分臂独立双时钟仅在小规模 rollout 中测风险边界，不直接占满 `N=100`。

### 5. `temporal_agg` 三步验证顺序与对称通过标准

1. **Step 1**：固定短周期 re-query（`temporal_agg=False`），与无聚合 `1×` 基线 `A0` 对照，验证时钟调度逻辑正确性；
2. **Step 2**：验证左右臂动作索引映射、线性/子步插值及 `1×` 时钟与 [eval_rollout_async.py](../bimanual/eval_rollout_async.py) 的位级/轨迹复现；
3. **Step 3**：将各臂动作重采样对齐至统一真实时间网格后再接入 `temporal_agg`，在冻结协议（`policy_last.ckpt`、`N=100` 配对初始位姿、`float64`）上对比基线。

**对称通过标准（需在 3 个训练 seed 上保持一致）**：
- 成功率不劣于对应基线；
- 执行时间具备统计意义的改善；
- 优于同等平均推进预算的全局时钟（B 组）；
- 不出现明显的碰撞、物体脱落或精密阶段（`3 -> 4`）退化。

### 6. 执行优先级

1. **控制器正确性验证**：`1×` 时钟精确复现原始 ACT；
2. **`Full ACT` 小规模探路**：先验分臂调速是否优于全局调速；
3. **接入无特权接触代理与滞回锁钟**：重点观测 `3 -> 4` 转化率与 C/D/E 因果链；
4. **测试 `DemoSpeedup orig` 基座**：单独矩阵验证接触段插值降速能否恢复精细动作；
5. **扩展至 `sim_transfer_cube_human`**：验证跨任务泛化与单顶视异步边界；
6. **训练期双时钟暂时冻结**：仅在推理期实验证明存在明确净收益后再解冻；多视角/双腕部相机扩展（如 RoboTwin / BiGym / ALOHA 双腕配置）与 Showcase（[README.md](../README.md)、[docs/index.html](index.html)）同步维护。
