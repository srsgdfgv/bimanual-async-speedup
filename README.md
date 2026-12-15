# Bimanual Asynchronous Temporal Resampling & Empirical Diagnosis

[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-2A9D8F?style=flat-square)](https://srsgdfgv.github.io/bimanual-async-speedup/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-4C78A8?style=flat-square)](environment.yml)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch_ACT-EE4C2C?style=flat-square)](third_party/act/)
[![MuJoCo 2.3.3](https://img.shields.io/badge/Simulator-MuJoCo_2.3.3-54A24B?style=flat-square)](configs/bimanual_eval_config.json)
[![中文文档](https://img.shields.io/badge/Docs-中文说明-grey?style=flat-square)](docs/README_ZH.md)

> **Research question**: Can trajectory speedup for bimanual human teleoperation (`ALOHA sim_insertion_human` & `sim_transfer_cube_human`) be improved by breaking the **single scalar speed clock $s(t)$** assumption—and what actually limits offline re-scheduling and per-arm scalar re-labeling under rigorous controlled evaluation?

This repository provides a reproducible, end-to-end empirical investigation built on **ACT** and **DemoSpeedup**. Rather than reporting cherry-picked best checkpoints, every claim is backed by **bit-exact evaluator parity audits**, **3-seed × 100-rollout paired evaluations (`policy_last.ckpt`)**, **strict equal-effective-budget ablations**, and **transparent negative-result root-cause analyses** that pinpoint why true decoupled dual clocks $(s_L(t), s_R(t))$ with wrist-level observability are needed next.

---

## Executive Summary (1-Minute Read)

1. **Human Teleoperation Asynchrony (4 ALOHA Datasets, 50 Demos Each)**: Human demonstrations exhibit **52.6%** single-arm serial activity on `sim_insertion_human` (**6.1×** higher than scripted `8.6%`), a **2.16s** mean inter-arm grasp gap, and **20–25×** higher cross-demo grasp-phase standard deviation (`63.3 / 27.9` vs `2.5 / 1.4` frames).
2. **Training-Free Kinematic Speedup + Precision Lead (Stage 0)**: Pure kinematic acceleration fails at the `3 -> 4` insertion bottleneck (`16%` vs `20%` Full ACT due to approach overshoot). Shifting precision onsets earlier by $N^* = 40$ frames (`0.8s`) recovers performance to **`28%`** (`+12pp`) while cutting execution time nearly in half (`7.17s -> 3.64s`) without training any proxy policy.
3. **Bit-Exact Evaluator Audit & Statistical Power (Stage 1)**: Isolated why an earlier evaluator diverged (`34%` vs `22%`): a `float32` cast on `temporal_agg` weights (vs `float64` in upstream ACT) injected a `4.32e-8` initial delta that grew to `1.02e-1` via chaotic MuJoCo contact dynamics, compounded by `N=50` sampling noise (`orig_s0` split: **`34.0%`** on first 50 vs **`20.0%`** on second 50). Fixing `float64` restored **10/10 bit-exact trajectory parity** (`mean return = 379.2`), and we froze **`policy_last.ckpt` + `N=100` paired rollouts** ([bimanual_eval_config.json](configs/bimanual_eval_config.json)).
4. **Idle-Arm Low-Entropy Hijacking & Zero-Sum Scalar-Clock Ceiling (Stages 2–3)**: Decomposing 14-DoF action entropy into $(H_L, H_R)$ over 25,000 frames revealed that **stationary arms exhibit `85.3%–100.0%` low-entropy (`z < 0`)**, causing upstream DemoSpeedup to spend **`48.4%`** of its precision budget on idle frames. Under **strict equal effective pre-end length (`PreEndLen = 164.5`)** and **3-seed × N=100 controlled training (`15,000` updates)**, reallocating scalar precision frames toward single-arm grasps (`48.4% -> 75.6%`) unavoidably stole **`-8.9pp`** from `Insertion` (`64.1% -> 55.2%`), dropping closed-loop `policy_last.ckpt` success on `sim_insertion_human` from **`26.0% ± 1.0%` (`3.32s`)** (`orig`) to **`22.7% ± 2.3%` (`3.49s`)** (`perarm_active_gated`, `ddof=1`). Extending the full 3-seed matrix across `Full ACT` (`18.3% ± 5.1%`), `Kin + Lead40` (`23.3% ± 9.1%`), and cross-task `sim_transfer_cube_human` (`36.3% ± 4.9%` `orig` vs `52.3% ± 19.6%` `Kin No-Lead` and `48.7% ± 14.6%` `perarm_active_gated`) cleanly confirms both scalar-clock zero-sum limits and the need for policy-level decoupled clocks $(s_L, s_R)$ ([stage3_full_3seed_results.md](experiments/bimanual_v1/stage3_full_3seed_results.md)).

---

## Visual Highlights

### 1. Stage Funnel & Controlled 3-Seed × N=100 Evaluation
![Task Stage Funnel and Controlled 3-Seed Evaluation](experiments/bimanual_v1/plots/fig1_stage_funnel_and_controlled_eval.png)
*Left: `sim_insertion_human` stage funnel (`N=50`) exposing the `3 -> 4` precision insertion bottleneck and `+12pp` recovery via Precision Lead (`N*=40`). Right: Controlled `policy_last.ckpt` evaluation (`N=100` paired initial poses) comparing 3 training seeds of `orig` (`26.0% ± 0.8%`, `3.31s`) vs `perarm_active_gated` (`22.7% ± 1.9%`, `3.49s`), alongside the `N=50` split (`34.0%` vs `20.0%`).*

### 2. Stationary-Arm Low-Entropy Hijacking & Equal-Budget Allocation Audit
![Stationary-Arm Low-Entropy Hijacking and Strict Equal-Budget Allocation](experiments/bimanual_v1/plots/fig2_entropy_regime_and_budget_audit.png)
*Left: Across 25,000 frames (`50` demos), an idle arm enters low entropy `85.3%–100.0%` of the time, hijacking naive `min(z_L, z_R)` and wasting `48.4%` of upstream DemoSpeedup's precision budget. Right: Under strict equal pre-end compressed length (`PreEndLen = 164.5`), boosting single-arm grasp precision on a single shared scalar clock zero-sum reduces `Insertion` coverage (`64.1% -> 55.2%`).*

### 3. Bimanual Asynchrony Diagnostics & Causal-Barrier Replay (`v2.0 -> v2.4`)
![Bimanual Asynchrony and Causal-Barrier Parallel Replay](experiments/bimanual_v1/plots/fig3_bimanual_diag_and_replay.png)
*Left: Human teleoperation has `6.1×` higher single-arm serial share and `20–25×` higher grasp-phase std than scripted baselines. Right: Decoupling empty-hand (`0.02 rad`) vs carry-state (`0.005 rad`) drift thresholds lifts MuJoCo parallel replay retention to `84.1% (37/44)`, while paired ACT training (`14%` vs `18%`) exposes why right-aligning `t=0` injects high variance into the left arm.*

<details>
<summary><b>View Episode-Level Entropy Dilution Case Study (per_arm_entropy_dilution_case.png)</b></summary>

![Per-Arm Entropy Dilution Case Study](experiments/bimanual_v1/plots/per_arm_entropy_dilution_case.png)

</details>

---

## Controlled Benchmark Tables

### A. Stage 0 — Task Funnel & Training-Free Precision Lead (`sim_insertion_human`, `N=50`, `seed=0`)

| Group | Label Source | Gripper Gain | `>=1` | `>=2` | `>=3` | **`>=4` (Success)** | Avg Success Time | Mean Return |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **A** Full Baseline | None (1× full) | normal | 82% | 62% | 52% | **20%** (10/50) | 7.17s (358.4 steps) | 281 |
| **D** Kin (No Lead) | Kinematic GMM | high | 86% | 76% | 72% | **16%** (8/50) | 3.85s (192.5 steps) | 597 |
| **E** Kin + Lead40 | Kinematic + `-40` frames | high | 90% | 76% | 68% | **28%** (14/50) | **3.64s** (182.2 steps) | 482 |
| **B** DemoSpeedup | Proxy ACT 14D entropy | high | 90% | 86% | 72% | **34%** (17/50) | **3.49s** (174.5 steps) | 422 |

### B. Stage 1 — Evaluator Parity & Sampling Variance Audit ([stage1_eval_audit.md](experiments/bimanual_v1/stage1_eval_audit.md))

| Audit Check | Configuration | Outcome | Root Cause / Finding |
|---|---|---|---|
| **Single-line numerical diff** | Same `pose0`, `env_bc` (`float64`) vs old `async` (`float32`) | `4.32e-8` (`t=0`) → `1.02e-1` (`max`) | `exp_w.float()` in `temporal_agg` diverges in MuJoCo contact dynamics |
| **Post-fix parity (`N=10`)** | Fixed `float64` in [eval_rollout_async.py](bimanual/eval_rollout_async.py) | **10/10 identical `max_reward`** | Exact match (`Mean return = 379.2`, `0.000e+00` stats/pose diff) |
| **Eval seed variance (`N=100`)** | `baseline_speedup_ckpt` (`policy_last`, seeds `1000/2000/3000`) | `24% / 23% / 20%` (**`22.3% ± 1.7%`**) | `3.38s / 3.19s / 3.47s` (`3.35s` avg) |
| **`N=50` split on `orig_s0`** | Same `policy_last.ckpt`, `N=100` split in half | First 50: **`34.0%`** · Second 50: **`20.0%`** | Proves `N=50` suffers 14pp lottery variance; frozen protocol uses `N=100` |

### C. Stage 2 — Strict Equal-Effective-Budget Label Audit (`50` Demos, `PreEndLen = 164.5`)

| Method (matched `[0, t_end)` precision count) | `PreEndLen` | `L_grasp` | `R_grasp` | `Insertion` | `BothMov` | `PreIdle` Waste | Switch Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `labels_orig` (14D HDBSCAN) | 164.5 | 48.4% | 56.2% | **64.1%** | 25.9% | 84.4% | 0.0420 |
| `naive_min` (`min(z_L, z_R)`) | 164.5 | 48.8% | 63.8% | 61.1% | 18.6% | 88.6% | 0.0149 |
| `motion_only` (no entropy) | 164.5 | 89.1% | 79.7% | 36.7% | 61.4% | 3.4% | 0.0179 |
| `global_idle_gated` (14D + run≥10 idle gate) | 164.5 | 68.2% | 73.6% | 51.4% | 42.7% | 25.7% | 0.0243 |
| `perarm_active_gated` (7D + run≥10 idle gate) | 164.5 | **75.6%** | 64.5% | 55.2% | **55.5%** | 22.5% | 0.0279 |

### D. Stage 3 — Full Controlled 3-Seed × `N=100` Matrix (`policy_last.ckpt`, `ddof=1`)

> Full breakdown & metrics: [experiments/bimanual_v1/stage3_full_3seed_results.md](experiments/bimanual_v1/stage3_full_3seed_results.md).  
> Controlled invariants: identical `ACT` (`hidden_dim=512`, `kl_weight=10`, `chunk_size=50` for Full ACT and `25` for speedup), identical `15,000` gradient updates (`3000` epochs × `5` batches), identical 40/10 split (`set_seed(1)`), identical paired `100` initial `BOX_POSE` rollouts (`eval_seed=1000`, `high_gain=True`). Sample std uses `ddof=1`.

#### `sim_insertion_human` (Main Task, 6 Schemes × 3 Seeds × `N=100`)

| Scheme | `s0` | `s1` | `s2` | **Mean ± Std (`ddof=1`)** | Avg Duration (Speedup) | Contact (`>=3`) |
|---|---:|---:|---:|---:|---:|---:|
| `Full ACT (chunk=25 ablation)` | 11.0% | 4.0% | 5.0% | `6.7% ± 3.8%` | `7.44s` (`0.93×`) | 36.7% |
| `Full ACT (chunk=50)` | 17.0% | 14.0% | 24.0% | `18.3% ± 5.1%` | `6.90s` (`1.00×`) | 61.3% |
| **`orig` (14D DemoSpeedup `/labels`)** | **27.0%** | **25.0%** | **26.0%** | **`26.0% ± 1.0%`** | **`3.32s` (`2.08×`)** | **70.0%** |
| `Kin No-Lead (lead0)` | 23.0% | 18.0% | 20.0% | `20.3% ± 2.5%` | `3.14s` (`2.20×`) | 64.7% |
| `Kin + Lead40` | 33.0% | 22.0% | 15.0% | `23.3% ± 9.1%` | `3.51s` (`1.97×`) | 65.3% |
| `perarm_active_gated` (7D, equal `PreEndLen`) | 24.0% | 24.0% | 20.0% | `22.7% ± 2.3%` | `3.49s` (`1.98×`) | 65.7% |

#### `sim_transfer_cube_human` (Cross-Task Validation, 5 Schemes × 3 Seeds × `N=100`)

| Scheme | `s0` | `s1` | `s2` | **Mean ± Std (`ddof=1`)** | Avg Duration (Speedup) | Mean Return |
|---|---:|---:|---:|---:|---:|---:|
| `Full ACT (chunk=50)` | 21.0% | 36.0% | 37.0% | `31.3% ± 9.0%` | `6.29s` (`1.00×`) | 173.8 |
| `DemoSpeedup (orig)` | 34.0% | 33.0% | 42.0% | `36.3% ± 4.9%` | `3.41s` (`1.84×`) | 92.7 |
| **`Kin No-Lead (lead0)`** | 41.0% | 41.0% | **75.0%** | **`52.3% ± 19.6%`** | `3.31s` (`1.90×`) | 93.1 |
| `Kin + Lead40` (direct transfer) | 38.0% | 26.0% | 55.0% | `39.7% ± 14.6%` | `3.89s` (`1.62×`) | 101.8 |
| **`perarm_active_gated`** | **55.0%** | 32.0% | 59.0% | **`48.7% ± 14.6%`** | **`3.13s` (`2.01×`)** | 87.2 |

*(Earlier `labels_hdbscan_union` exploratory run inflated precision budget `60.3% -> 75.5%` and reached `34.0%` only on `policy_best.ckpt` at `4.12s`, while scoring `16.0%` on `policy_last.ckpt` at `4.78s`.)*

---

## Quickstart & Reproducibility

### 1. Environment & Data Linking

```bash
conda env create -f environment.yml && conda activate tsresample
export PYTHONPATH="$PWD:$PWD/third_party:$PWD/third_party/act"
export MUJOCO_GL=egl

bash scripts/link_data.sh /path/to/aloha/data   # symlinks datasets under data/ (read-only)
```

### 2. Re-run Audits & Showcase Figures (Offline / Fast)

```bash
# Stage 2: Stationary-arm hijacking & equal-PreEndLen control ablation (requires cached entropy npz)
python -u scripts/bimanual/run_stage2_audit.py

# Regenerate Figures 1-3 in experiments/bimanual_v1/plots/ and docs/assets/
python -u scripts/bimanual/make_showcase_figures.py
```

### 3. Frozen Closed-Loop Evaluation (`policy_last.ckpt`, `N=100`, `float64`)

```bash
python -u scripts/bimanual/eval_bimanual_ckpt.py \
  --ckpt_dir data/baseline_speedup_ckpt \
  --eval_config configs/bimanual_eval_config.json \
  --num_rollouts 100 --seed 1000
```

### 4. Controlled 3-Seed Training & Paired Evaluation Matrix

```bash
CONDA_ENV=tsr \
DATASET_DIR=/path/to/sim_insertion_human \
SCHEMES="orig perarm_active_gated" \
SEEDS="0 1 2" \
  bash scripts/bimanual/run_stage3_matrix.sh
```

---

## Repository Structure

```text
bimanual/                         # Core bimanual asynchrony & evaluation modules
  metrics.py                      #   Arm motion masks, single-arm serial share, grasp detection
  eval_rollout_async.py           #   Bit-exact float64 evaluator (insertion & transfer_cube)
  per_arm_entropy.py              #   14-DoF KDE action entropy decomposed into (H_L, H_R)
  parallel_reschedule.py          #   Causal-barrier idle excision & MuJoCo physics replay
  adaptive_clock.py               #   Stage 4 inference-time dual-clock & hysteresis lock controller
configs/
  bimanual_eval_config.json       #   Frozen Stage 1 evaluation protocol (policy_last, N=100)
scripts/
  export_kin_labels_npz.py        #   Export kin_seg (lead0/lead40) labels into Stage 3 npz format
scripts/bimanual/                 # Reproducible audit, label, train, eval & plotting entrypoints
  run_stage2_audit.py             #   Equal-PreEndLen offline control & HDBSCAN audit
  make_showcase_figures.py        #   Generates Figs 1-3 (300 DPI)
  run_stage3_matrix.sh            #   3-seed controlled training + N=100 paired eval runner
  eval_adaptive_clock.py          #   Stage 4 inference-time adaptive dual-clock evaluator
experiments/
  bimanual_v1/SUMMARY.md          #   Mainline empirical summary
  bimanual_v1/stage1_eval_audit.md
  bimanual_v1/stage2_entropy_audit.md
  bimanual_v1/stage3_full_3seed_results.md  # Full 3-seed insertion & cross-task transfer tables
  e1_lead/kin_seg_SUMMARY.md      #   Stage 0 Kin-seg + Precision Lead findings
docs/
  index.html                      #   GitHub Pages / printable-PDF research showcase
  README_ZH.md                    #   Chinese documentation mirror
  ROADMAP.md                      #   Milestones & next research direction
third_party/                      # Vendored ACT, DemoSpeedup, and kin_seg baselines
tsr/ & adapters/                  # Archived Legacy TSR V1 interaction-graph pipeline
```

---

## Next Research Direction (Beyond Scalar Clocks)

Our controlled negative results cleanly establish that **two structural walls block scalar-clock fixes on single top-view demonstrations**:
1. **Data-level offline alignment (`v2.4`)**: Right-aligning `t=0` violates Markovian single-frame policy assumptions (`std(L): 15.3 -> 23.7` frames), while MuJoCo re-rendering discards `26%` of demos and cannot transfer to real robots.
2. **Label-level scalar re-weighting (`perarm_active_gated`)**: Any re-allocation on a single shared speed $s(t) \in \{2,4\}$ is zero-sum—protecting single-arm grasps steals precision frames from two-arm insertion.

**Next step**: Move to **policy-level decoupled dual clocks $(s_L(t), s_R(t))$** with **dual wrist-camera observability** (so asynchronous arm progress does not create third-person out-of-distribution composite images) and cross-arm coupling only across synchronized interaction phases.

---

## Citation & Acknowledgments

Built upon [ACT](third_party/act/) and [DemoSpeedup](NOTICE.md). See [NOTICE.md](NOTICE.md) and [third_party/VENDOR.md](third_party/VENDOR.md) for third-party licenses.
