# 路线图（Roadmap）

## 已完成里程碑

| 阶段 | 核心产出 | 代码 / 报告位置 |
|---|---|---|
| **Stage 0** | 复现 DemoSpeedup 剥离夹爪 PD 增益混杂（`20% → 34%`）；验证运动学分段 + Precision Lead 补偿（`16% → 28%`） | `third_party/kin_seg/`、`experiments/e1_lead/` |
| **Stage 1（已归档）** | Legacy TSR V1 交互图重采样管线与 `regrid` 协议排查，定位观测饥饿与步长抖动后主动止损 Pivot | `tsr/`、`adapters/`、[docs/LEGACY_TSR_V1.md](LEGACY_TSR_V1.md) |
| **Stage 2a（诊断）** | 4 数据集双臂串行定量诊断 + 14-DoF 动作熵拆解为 $(H_L, H_R)$，实证人类 `52.6%` 串行与抓握熵稀释 | `bimanual/metrics.py`、`bimanual/per_arm_entropy.py` |
| **Stage 2b（物理重排）** | 因果同步屏障并行重排 + MuJoCo 回放校验（`v2.4` 空/持物阈值解耦保持率 **`84.1%` (37/44)**）；37 对配对训练排除 1× 空切+右对齐方案 | `bimanual/parallel_reschedule.py`、[experiments/bimanual_v1/SUMMARY.md](../experiments/bimanual_v1/SUMMARY.md) |
| **Stage 2c（Option 1）** | 50 条全量逐臂熵审计与 `labels_hdbscan_union` 闭环评测（`policy_best 34.0%`，定位并集预算膨胀 `60.3% → 75.5%`） | `scripts/bimanual/build_per_arm_labels.py`、[experiments/EXPERIMENT_LOG.md](../experiments/EXPERIMENT_LOG.md) |

---

## Stage 3：下一步研究推进（Next Steps）

1. **公平因果验证（等预算对照组）**：在同超参下训练并评测 `labels_budget_matched`（严格守恒 `60.3%` 精密预算，切换率 `0.0128`），对比原版 14-DoF `/labels`（`16%`/`22%`）与 `labels_hdbscan_union`（`34%`），剥离并集预算膨胀影响。
2. **分臂独立调速与不污染左手的对齐机制**：解除 `v2.4` 的 1× 原速约束，结合逐臂熵 $(H_L, H_R)$ 独立压缩两臂空程，同时用左对齐或每臂独立步长条件化消除“右对齐方差传染”。
3. **免仿真重渲染的真机可用范式**：探索双腕部视角局部观测解耦 + 策略层异步 Chunk / 独立前瞻步长预测，并扩展至多视角或长程双臂基准（如 RoboTwin / BiGym / ALOHA 双腕部任务）。
4. **补齐多 Seed 统计与论文主图**：在集群补充 `seed 0/1/2` 对照与全量 20/50 条诊断图。
