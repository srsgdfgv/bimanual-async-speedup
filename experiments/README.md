# 实验结果（仅摘要与轻量图表入 git）

- **全项目实验总账与方法演进日志**：[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)（强烈建议从这里看起，含每轮实验动机、设定、实测、诊断与调整决策）
- **当前主线实验汇总表与图**：[bimanual_v1/SUMMARY.md](bimanual_v1/SUMMARY.md)

| 目录 | 对应实验 |
|---|---|
| `bimanual_v1/` | **当前主线**：双臂异步诊断、因果屏障并行重排与分臂熵反稀释汇总（含 `plots/*.png`） |
| `e1_lead/` | Legacy V1：Precision Lead 扫描与混杂排查（历史归档） |
| `e2_label_diag/` | 预留：标签与感知诊断 |
| `e3_downstream/` | 预留：下游主对比 |
| `e4_generalization/` | 预留：跨任务 / 跨本体泛化 |
| `e5_dp/` | 预留：Diffusion Policy 复验 |

大文件（`*.ckpt`、`*.hdf5`、`*.npz`、视频、完整训练 log）放本机 `data/outputs/` 或共享盘，**不要** `git add`。
