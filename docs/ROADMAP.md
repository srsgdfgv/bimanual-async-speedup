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

## Stage 4：下一步研究推进（Next Steps）

1. **策略层真正异步双时钟 $(s_L(t), s_R(t))$**：放弃单一全局标量倍率 $s(t)$ 与离线重渲染，探索协同段锁钟 + 解耦段分臂独立 Action Chunk 步长预测，同时验证单顶视下相位偏移的 OOD 视觉边界。
2. **双腕部视角局部观测解耦与跨任务泛化**：扩展至带腕部相机的多视角双臂基准（如 RoboTwin / BiGym / ALOHA 双腕部任务）以及 `sim_transfer_cube_human`，彻底消除第三视角异步构型 OOD 漂移。
3. **Showcase 与科研沉淀**：通过 [README.md](../README.md) 与 GitHub Pages（[docs/index.html](index.html)）持续维护完整可复现实验资产。
