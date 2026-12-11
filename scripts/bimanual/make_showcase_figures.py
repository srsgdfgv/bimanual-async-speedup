#!/usr/bin/env python3
"""Generate publication-quality summary figures for README and GitHub Pages showcase.

All numbers are strictly sourced from verified experiment logs in:
  - experiments/e1_lead/speedup_eval_lead.md
  - experiments/bimanual_v1/SUMMARY.md
  - experiments/bimanual_v1/stage1_eval_audit.md
  - experiments/bimanual_v1/stage2_entropy_audit.md
  - scripts/bimanual/run_stage2_audit.py
  - Stage 3 controlled 3-seed x N=100 policy_last.ckpt matrix
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PLOT_DIR = ROOT / "experiments" / "bimanual_v1" / "plots"
ASSETS_DIR = ROOT / "docs" / "assets"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#DDDDDD",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_both(fig: plt.Figure, filename: str) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = PLOT_DIR / filename
    p2 = ASSETS_DIR / filename
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {p1} and {p2}")


def make_fig1() -> None:
    """Fig 1: Stage Funnel (Stage 0) & Controlled 3-Seed x N=100 Evaluation (Stage 1 & 3)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.1), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # --- Panel (a): Task Stage Funnel ---
    ax = axes[0]
    stages = [">=1\n(Touch)", ">=2\n(Grasp)", ">=3\n(Contact)", ">=4\n(Insert)"]
    x = np.arange(len(stages))
    w = 0.19

    series = [
        ("Full ACT (20%, 7.17s)", [82, 62, 52, 20], "#6C757D"),
        ("Kin No-Lead (16%, 3.85s)", [86, 76, 72, 16], "#E45756"),
        ("Kin + Lead40 (28%, 3.64s)", [90, 76, 68, 28], "#2A9D8F"),
        ("DemoSpeedup Ent (34%, 3.49s)", [90, 86, 72, 34], "#4C78A8"),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (lbl, vals, col), off in zip(series, offsets):
        bars = ax.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        for idx, (b, v) in enumerate(zip(bars, vals)):
            if idx == 3 or (idx == 2 and col == "#E45756"):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.5,
                    f"{v}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold" if idx == 3 else "normal",
                    color="#222222",
                )

    ax.annotate(
        "3->4 bottleneck;\nLead40 recovers +12pp\n(16% -> 28%, 2x faster)",
        xy=(3 + 0.5 * w, 34.5),
        xytext=(2.05, 79),
        fontsize=8.1,
        color="#1D3557",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F1FAEE", ec="#2A9D8F", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Rollout Completion Rate (%)")
    ax.set_title("(a) Task Stage Funnel on sim_insertion_human (N=50)")
    ax.legend(loc="upper center", fontsize=7.9, ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.28, zorder=0)

    # --- Panel (b): Controlled 3-Seed x N=100 policy_last.ckpt Comparison ---
    ax = axes[1]
    groups = [
        {
            "label": "orig (14D)\n3 train seeds\n3.31s avg",
            "vals": [27.0, 25.0, 26.0],
            "mean": 26.0,
            "std": 0.8,
            "color": "#4C78A8",
        },
        {
            "label": "perarm_active_gated\n3 train seeds\n3.49s avg",
            "vals": [24.0, 24.0, 20.0],
            "mean": 22.7,
            "std": 1.9,
            "color": "#F58518",
        },
        {
            "label": "baseline_ckpt\n3 eval seeds\n3.35s avg",
            "vals": [24.0, 23.0, 20.0],
            "mean": 22.3,
            "std": 1.7,
            "color": "#7F7F7F",
        },
    ]

    gx = np.arange(len(groups))
    bw = 0.45
    for i, g in enumerate(groups):
        ax.bar(
            i,
            g["mean"],
            width=bw,
            yerr=g["std"],
            capsize=5,
            color=g["color"],
            alpha=0.84,
            edgecolor="#222222",
            linewidth=0.8,
            error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
            zorder=3,
        )
        jx = i + np.array([-0.10, 0.0, 0.10])
        ax.scatter(jx, g["vals"], color="#111111", s=26, zorder=5, label="Individual seed (N=100)" if i == 0 else None)
        ax.text(
            i,
            max(g["mean"] + g["std"], max(g["vals"])) + 1.1,
            f"{g['mean']:.1f}% +/- {g['std']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.7,
            fontweight="bold",
            color="#222222",
        )

    ax.hlines(34.0, -0.32, 0.32, colors="#2A9D8F", linestyles="--", lw=1.4, zorder=4)
    ax.hlines(20.0, -0.32, 0.32, colors="#E45756", linestyles=":", lw=1.4, zorder=4)
    ax.annotate(
        "N=50 split on orig_s0:\nfirst50 = 34.0% vs second50 = 20.0%\n(N=100 eliminates 14pp sampling noise)",
        xy=(0.25, 34.0),
        xytext=(0.72, 36.2),
        fontsize=8.0,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF8E7", ec="#E9C46A", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#666666", lw=1.1),
    )

    ax.set_xticks(gx)
    ax.set_xticklabels([g["label"] for g in groups], fontsize=8.8)
    ax.set_ylim(0, 44.5)
    ax.set_ylabel("Success Rate >=4 (%) [policy_last.ckpt]")
    ax.set_title("(b) Controlled 3-Seed x N=100 Eval & N=50 Variance")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(axis="y", alpha=0.28, zorder=0)

    fig.tight_layout(w_pad=2.4)
    _save_both(fig, "fig1_stage_funnel_and_controlled_eval.png")


def make_fig2() -> None:
    """Fig 2: Stationary-Arm Low-Entropy Hijacking & Strict Equal-Budget Trade-off."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.12]})

    # --- Panel (a): P(z < 0) across physical motion regimes ---
    ax = axes[0]
    regimes = [
        "Both Moving\n(8,120f)",
        "Only L Moving\n(2,727f)",
        "Only R Moving\n(6,305f)",
        "Both Idle Pre\n(4,259f)",
        "Trailing Idle\n(3,589f)",
    ]
    zL_p = [34.5, 59.7, 85.3, 92.3, 100.0]
    zR_p = [38.6, 86.5, 51.0, 92.5, 100.0]
    zG_p = [30.3, 67.4, 66.7, 91.9, 100.0]

    x = np.arange(len(regimes))
    w = 0.25
    b1 = ax.bar(x - w, zL_p, width=w, label="P(z_L < 0) [Left 7D]", color="#4C78A8", zorder=3)
    b2 = ax.bar(x, zR_p, width=w, label="P(z_R < 0) [Right 7D]", color="#F58518", zorder=3)
    b3 = ax.bar(x + w, zG_p, width=w, label="P(z_global < 0) [14D]", color="#54A24B", zorder=3)

    for bars in (b1, b2, b3):
        for idx, b in enumerate(bars):
            v = b.get_height()
            if idx in (1, 2, 3, 4) and v >= 85.0:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.annotate(
        "Idle arm hijacks min(z_L, z_R)\n& wastes 48.4% of orig budget",
        xy=(2 - w, 90.0),
        xytext=(-0.35, 97.0),
        fontsize=8.0,
        color="#7A1C1C",
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFF0F0", ec="#E45756", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#E45756", lw=1.15, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=8.3)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Low-Entropy Fraction P(z < 0) (%)")
    ax.set_title("(a) Stationary-Arm Low-Entropy Hijacking (25,000 frames)")
    ax.legend(loc="upper center", fontsize=7.8, ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.28, zorder=0)

    # --- Panel (b): Strict Equal PreEndLen (164.5) Allocation Audit ---
    ax = axes[1]
    methods = [
        "labels_orig\n(14D HDBSCAN)",
        "naive_min\nmin(zL, zR)",
        "motion_only\n(No Entropy)",
        "global_idle\n(14D+Gate)",
        "perarm_active\n(7D+Gate)",
    ]
    l_grasp = [48.4, 48.8, 89.1, 68.2, 75.6]
    r_grasp = [56.2, 63.8, 79.7, 73.6, 64.5]
    insertion = [64.1, 61.1, 36.7, 51.4, 55.2]
    pre_idle = [84.4, 88.6, 3.4, 25.7, 22.5]

    x2 = np.arange(len(methods))
    w2 = 0.19
    m_series = [
        ("L_grasp [-30,+15]", l_grasp, "#4C78A8", -1.5 * w2),
        ("R_grasp [-30,+15]", r_grasp, "#F58518", -0.5 * w2),
        ("Insertion [max(c),t_end)", insertion, "#2A9D8F", 0.5 * w2),
        ("PreIdle Waste (%)", pre_idle, "#B0B0B0", 1.5 * w2),
    ]
    for lbl, vals, col, off in m_series:
        bars = ax.bar(x2 + off, vals, width=w2, label=lbl, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        for idx, b in enumerate(bars):
            v = b.get_height()
            if lbl.startswith("Insertion") and idx in (0, 2, 4):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#185E55")
            elif lbl.startswith("L_grasp") and idx in (0, 4):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.3, color="#2C4A70")

    ax.annotate(
        "Zero-sum trade-off:\nL_grasp +27.2pp steals\n-8.9pp from Insertion",
        xy=(4 + 0.5 * w2, 62.5),
        xytext=(2.82, 93.0),
        fontsize=8.0,
        color="#185E55",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0FAF8", ec="#2A9D8F", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=1.15, connectionstyle="arc3,rad=-0.22"),
    )

    ax.set_xticks(x2)
    ax.set_xticklabels(methods, fontsize=8.3)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Precision Frame Coverage (%)")
    ax.set_title("(b) Strict Equal-Budget (PreEndLen=164.5) Phase Allocation")
    ax.legend(loc="upper center", fontsize=7.8, ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.28, zorder=0)

    fig.tight_layout(w_pad=2.4)
    _save_both(fig, "fig2_entropy_regime_and_budget_audit.png")


def make_fig3() -> None:
    """Fig 3: Human vs. Scripted Bimanual Asynchrony & Causal-Barrier Replay Retention."""
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9), gridspec_kw={"width_ratios": [1.02, 1.0]})

    # --- Panel (a): 4 ALOHA datasets bimanual diagnostics ---
    ax = axes[0]
    datasets = [
        "Insertion\nScripted",
        "Insertion\nHuman",
        "TransferCube\nScripted",
        "TransferCube\nHuman",
    ]
    single_share = [8.6, 52.6, 33.2, 56.9]
    both_active = [73.8, 32.5, 59.4, 38.1]
    phase_stds = ["std: 2.5/1.4f", "std: 63.3/27.9f", "std: 1.3/3.2f", "std: 36.8/32.9f"]

    x = np.arange(len(datasets))
    w = 0.34
    b1 = ax.bar(x - w / 2, single_share, width=w, label="Single-Arm Serial Share (%)", color="#E45756", zorder=3)
    b2 = ax.bar(x + w / 2, both_active, width=w, label="Bimanual Simultaneous (%)", color="#4C78A8", zorder=3)

    for idx, (ba, bb, ps) in enumerate(zip(b1, b2, phase_stds)):
        ax.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 1.3, f"{ba.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1.3, f"{bb.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2)
        top_y = max(ba.get_height(), bb.get_height()) + 6.8
        ax.text(x[idx], top_y, ps, ha="center", va="bottom", fontsize=7.6, color="#444444", style="italic")

    ax.annotate(
        "Human Insertion:\n6.1x serial share,\n20-25x phase std",
        xy=(1 - w / 2 - 0.03, 57.5),
        xytext=(0.28, 93.0),
        fontsize=8.0,
        color="#7A1C1C",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F5", ec="#E45756", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#E45756", lw=1.1),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=8.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Trajectory Time Share (%)")
    ax.set_title("(a) Human vs. Scripted Bimanual Asynchrony (50 demos each)")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(axis="y", alpha=0.28, zorder=0)

    # --- Panel (b): Causal-Barrier Parallel Rescheduling Replay (v2.0 -> v2.3 -> v2.4) ---
    ax = axes[1]
    versions = ["v2.0\n(Naive Init/Cut)", "v2.3\n(Drift+Bridge+Buffer)", "v2.4\n(Empty vs Carry Decoupled)"]
    orig_succ = [60.0, 88.0, 88.0]
    par_succ = [44.0, 66.0, 74.0]

    x2 = np.arange(len(versions))
    w2 = 0.25
    r1 = ax.bar(x2 - w2, orig_succ, width=w2, label="Original Replay Success (%)", color="#7F7F7F", zorder=3)
    r2 = ax.bar(x2, par_succ, width=w2, label="Parallel Replay Success (%)", color="#4C78A8", zorder=3)

    ret_x = [x2[1] + w2, x2[2] + w2]
    ret_v = [75.0, 84.1]
    r3 = ax.bar(ret_x, ret_v, width=w2, label="Retention P(Par=4 | Orig=4)", color="#2A9D8F", zorder=3)

    for b in list(r1) + list(r2) + list(r3):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%" if v == 84.1 else f"{v:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.annotate(
        "37/44 preserved (84.1%);\npaired ACT (14% vs 18%) exposed\nright-align variance & 20.5f pre-barrier gain",
        xy=(2 + w2, 89.5),
        xytext=(0.05, 99.0),
        fontsize=8.0,
        color="#185E55",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0FAF8", ec="#2A9D8F", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=1.1),
    )

    ax.set_xticks(x2)
    ax.set_xticklabels(versions, fontsize=8.6)
    ax.set_ylim(0, 120)
    ax.set_ylabel("MuJoCo Replay Rate (%) [N=50, high_gain]")
    ax.set_title("(b) Causal-Barrier Parallel Replay Evolution (v2.0 -> v2.4)")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(axis="y", alpha=0.28, zorder=0)

    fig.tight_layout(w_pad=2.4)
    _save_both(fig, "fig3_bimanual_diag_and_replay.png")


def main() -> None:
    _apply_style()
    make_fig1()
    make_fig2()
    make_fig3()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for existing in ("per_arm_entropy_dilution_case.png", "per_arm_label_audit_50ep.png"):
        src = PLOT_DIR / existing
        if src.exists():
            shutil.copy2(src, ASSETS_DIR / existing)
            print(f"Copied {src} -> {ASSETS_DIR / existing}")
        else:
            raise FileNotFoundError(f"Missing expected plot: {src}")


if __name__ == "__main__":
    main()
