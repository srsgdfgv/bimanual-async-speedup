下面是对整个项目从起点到当前进展的完整梳理。

---

## 1. 初始 Paper 与起点

- **初始论文**：**DemoSpeedup**（CoRL 2025，Lingxiao Guo 等，`lingxiao-guo/DemoSpeedup`）。
- **核心思想**：在模仿学习示范中，运送/自由空间段可以跳帧加速（大步长），精细操作段需要密采样（小步长）。DemoSpeedup 先训一个代理策略，用**动作不确定性/熵**给每帧打二值标签（`/labels`，precision vs casual），再按 2/4 步长压缩示范，重新训练下游 ACT（ALOHA 仿真，主任务 `sim_insertion_human`，50 条示范，`DT=0.02s`）。
- **起点基线（旧仓库复现，ACT · 3000 epoch · seed 0 · 50 rollout）**：
  - **A（Full Baseline，普通夹爪）**：成功率 **20%**，平均成功时长 **7.17s**（358 步），return 281。
  - **B（Entropy DemoSpeedup，高增益夹爪）**：成功率 **34%**，平均成功时长 **3.49s**（175 步），return 422。

---

## 2. 前期探索：运动学分段（Kin-seg）与 Precision Lead 发现

- **探索动机**：DemoSpeedup 的熵标签必须先训代理策略才能打标，成本高；想看能不能直接从示范自身的运动学信号打标签。
- **做法**：在 `third_party/kin_seg/` 用关节运动学特征 + GMM 分段，得到与官方 `/labels` 约 **73.5%** 对齐的二值标签。
- **关键发现（旧仓库 `experiments/e1_lead/speedup_eval_lead.md`）**：
  - **D（Kin 无 lead）**：成功率只有 **16%**（低于 Full 20%）。看视频发现失败模式是**接近→插入段太快，过冲后卡在 reward=3**（≥3 达到 72%，return 高达 597，但插不进）。
  - **E（Kin + lead40，即把精密段起点提前 40 帧 ≈ 0.8s）**：成功率从 **16% → 28%**，超过 Full（20%），接近 Entropy（34%），成功时间 3.64s。
- **结论**：**提前保护接近段（Precision Lead）有效**，但纯运动学标签仍落后熵标签 6 个百分点，说明「只看关节速度」缺少**与物体的空间交互语义**。

---

## 3. 新想法：交互驱动的自适应时序重采样（TSR / I-TTR）

从「为什么熵比运动学好」出发，提出 **TSR（Interaction-driven Temporal Resampling）**，不再依赖代理策略熵，也不用电流/力矩，而是直接从**交互几何上的控制精度需求**定义每帧的采样频率：

1. **判据本质**：不是熵、不是纯运动学，而是**任务敏感度 / 几何容差约束**——离得远、走得慢可以稀；靠近快、接触中相对拧动大、刚接触切换时必须密。
2. **跨具身思路**：机器人侧通过 **FK** 把录制 `qpos` 映射到世界系末端/指尖关键点，标注全在**笛卡尔交互几何**上做，不依赖关节角本身（当前已落地 ALOHA FK；换机械臂只需替换 FK 与效应器定义 + 任务交互图）。
3. **统一对照协议**：
   - 把所有压缩方法解耦成统一接口 `keep_idx`（+ `t_keep`, `dt_keep`）。
   - 同一次对比内，各方法共享同一保留率 **ρ**（由熵标签 2/4 步长均值定预算），只比「帧留在哪里」。
   - 下游 ACT 采用 **regrid**（保留帧映射到统一控制步长，不把时间语义变化混成重采样效果）。
4. **后续设想（未实现）**：
   - **V2**：用多示范关系熵自动估接触容差（减少手调 `eps_pos/eps_rot`）。
   - **P4**：用离线几何标签作为监督，训练 **TTR-Net** 在线预测采样密度。

---

## 4. 具体实现（仓库 `tsresample` / `i-ttr`）

已从零搭起独立、可复现的新仓库（不 fork DemoSpeedup，一次性 vendor ACT 与 kin_seg，HDF5 示范用软链不入库）：

### 4.1 物体状态恢复与 FK（`tsr/embodiment/fk_keypoints.py`、`tsr/perception/gt_replay.py`、`sim_tools/track_episodes.py`）
- **遇到的问题**：ALOHA 仿真 HDF5 里没有存 `env_state`（物体真值位姿），纯开环 action 回放会偏、夹持搬运时会抖。
- **实现**：每帧硬设录制机器人 `qpos` + MuJoCo 子步物理更新物体；夹爪捏住后**刚体锁定（weld）**到夹爪直到松手；其余帧拿渲染分割与录制图像算 IoU，低于阈值（0.70）回退视觉优化。离线缓存到 `data/outputs/tsr/<task>/track/`。

### 4.2 交互图与信号提取（`configs/tasks/sim_insertion_human.yaml`、`tsr/interaction/pairs.py`）
- 任务配置声明实体（左/右指 `E_L/E_R`、红柱 `peg`、蓝座 `socket`、孔 `socket_hole`）和**任务相关交互对**：`(E_R, peg)`、`(E_L, socket)`、`(peg, socket_hole)`。
- 每对计算：
  - 表面最小距离并按 `char_size` 归一化 → 平滑间隙 \(g\)、变化率 \(\dot{g}\)；
  - 滞回接触判定 `contact`（\(g < 0.15\) 进入，\(g > 0.4\) 退出）；
  - 相对线速度 \(v_{\text{rel}}\) 与角速度 \(\omega_{\text{rel}}\)（Savitzky-Golay 平滑）。

### 4.3 三路采样频率 + Lead（`tsr/label/`）
- **Free 项**（`tau_term.py`）：\(f_{\text{free}} = \text{clip}\!\left(\frac{\max(0, -\dot{g})}{\kappa (g + g_0)},\, 0,\, f_{\max}\right)\)，Weber 相对精度（越近越密）。
- **Contact 项**（`contact_term.py`）：接触时 \(f_{\text{contact}} = \text{clip}\!\left(\max\left(\frac{|v_{\text{rel}}|}{\varepsilon_{\text{pos}}},\, \frac{|\omega_{\text{rel}}|}{\varepsilon_{\text{rot}}}\right),\, 0,\, f_{\max}\right)\)。
- **Event 项**（`event_term.py`）：接触开/关前后各 `0.1s` 强制 \(f_{\max}\)（离线可用未来信息）。
- **合并与 Lead**（`combine.py`）：所有交互对取逐帧 `max`，可选 `lead_max_filter`（把密区间提前 `lead_sec`）或 `chunk_lead_envelope`。

### 4.4 预算重采样与多方法统一（`tsr/resample.py`、`scripts/make_keep_idx.py`）
- 二分缩放密度使均值等于目标保留率 \(\rho\)（最低密度 \(1/s_{\max}=0.25\)），再做**累积密度积分抽帧**得到 `keep_idx`。
- `make_keep_idx.py` 统一支持 4 种方法：`tsr`、`entropy`（读 `/labels`）、`kin`（内存算 kin_seg，不写回共享盘 HDF5）、`full`，全部复用同一套时间 Lead。

### 4.5 下游 ACT 接入与一键扫描（`adapters/`、`scripts/`）
- `adapters/act_dataset.py`：`KeepIdxEpisodicDataset` 按 `keep_idx` 抽帧并对齐官方随机数采样逻辑（已通过 `check_dataset_equiv.py` 验证全帧时与官方 Dataset 逐项一致）。
- `adapters/train_act.py`：注入自定义 Dataset、`NUM_EPISODES` 覆盖、禁用交互式 resume（`TSR_NO_RESUME`）。
- `scripts/preflight.py`（环境/数据/EGL 渲染自检）、`scripts/run_lead_sweep.sh`（跟踪→算 ρ→打 keep→训练→高增益 eval→汇总 md）、`scripts/collect_results.py`。

---

## 5. 已做实验与效果

### 5.1 链路验证（本机）
1. **流程冒烟**（10 条 × 200 epoch × 5 rollout，`full` / `tsr0` / `tsr0.4`）：全链路跑通；成功率 0 是 200 epoch 严重欠训（val loss ≈ 0.9，正式约 0.06–0.08）。
2. **Eval 入口核验**：用旧的正式 Full ckpt 走本仓库 `train_act.py --eval`，5 次 rollout 成功率 **60%** → 证明评估链路正常。

### 5.2 实验室 RTX 5090 正式实验（50 条 · 3000 epoch · seed 0 · 50 rollout · 高增益 · `policy_last`）
已完成服务器环境部署（解决 `av` 编译、`cmake`/`egl_probe`、5090 `sm_120` 需 `torch 2.8.0+cu128` 及 `hydra` 缺包），同步了 **4 组完整结果和 200 个视频**到本地（`experiments/e1_lead/lead_analysis_local.md`）：

| 组 | ≥1 | ≥2 | ≥3 | **≥4（成功）** | =0 早死 | =3 卡住 | P(≥4\|≥3) | return | avg_len |
|---|---|---|---|---|---|---|---|---|---|
| **tsr lead0**（新协议） | 54% | 50% | 50% | **20%** | **46%** | 30% | **40%** | 232 | 187 |
| entropy lead0.2（新协议） | 86% | 74% | 64% | **18%** | 14% | 46% | 28% | 440 | 168 |
| **entropy lead0.4**（新协议） | 88% | 82% | 74% | **22%** | 12% | 52% | 30% | 450 | 185 |
| entropy lead0.8（新协议） | 84% | 68% | 62% | **8%** | 16% | 54% | 13% | 523 | 159 |
| 旧 full (A) | 82% | 62% | 52% | 20% | — | — | 38% | 281 | 358 |
| 旧 demo (B) | 90% | 86% | 72% | **34%** | — | — | 47% | 422 | 175 |
| 旧 kin (D) | 86% | 76% | 72% | 16% | — | — | 22% | 597 | 193 |
| 旧 kin+lead40 (E) | 90% | 76% | 68% | 28% | — | — | 41% | 482 | 182 |

> 注：TSR lead0 训练 `best val loss = 0.0806 @ epoch 1900`（旧 demo/kin 约 `0.065–0.069`）；`kin` 的新协议 lead 扫描在开始时被你手动停掉，尚未跑完。

---

## 6. 当前诊断与下一步最关键的问题

从上面的分阶段数据可以看出 **3 个明确信号**：

1. **TSR 的真实瓶颈在前半程（=0 占 46%）**：
   - 一半 rollout 连 reward≥1（抓起/靠近）都没过，远差于 entropy（≥1 有 84–88%）。
   - 但**一旦进入接触（≥3），TSR 的插稳转化率有 40%**，反而高于新协议下的 entropy（13–30%）。说明 TSR 的接触/插入段不弱，问题出在**早期运送→抓取接近段留帧不足、或早期 track/pair 信号缺失**。
2. **Lead 规律**：在 entropy 上 `0.4s (22%) ≥ 0.2s (18%) ≫ 0.8s (8%)`，过长的 lead 在固定保留预算下会挤占真正精细段的帧，反而显著掉点。
3. **协议差异必须先厘清**：同样是熵标签，新协议下最好只有 **22%**，远低于旧 DemoSpeedup 的 **34%**。差异可能来自：
   - 下游 **regrid** vs DemoSpeedup 原版 2/4 步长采样；
   - eval 写死了 **`policy_last.ckpt`** 而不是 `policy_best.ckpt`（比如 TSR best 在 1900 epoch，到 3000 epoch val loss 反而反弹到 0.14）；
   - 以及 `tsr0` 跑的是自然密度（`keep_ratio=0.454`），`entropy` 跑的是共享 \(\rho=0.410\)。