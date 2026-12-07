#!/usr/bin/env python3
"""Verification 1: Prove demo + policy bimanual asynchrony and per-arm entropy dilution/drag."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "third_party", ROOT / "third_party" / "act"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bimanual.eval_rollout_async import rollout_insertion_policy  # noqa: E402
from bimanual.metrics import summarize_trajectory_set  # noqa: E402
from bimanual.per_arm_entropy import compute_per_arm_entropy  # noqa: E402

DEFAULT_ACT_CKPT = "/home/lee/projects/demospeedup/aloha/data/outputs/ACT_ckpt/sim_insertion_human_e3000"
DEFAULT_DS_CKPT = "/home/lee/projects/demospeedup/aloha/data/outputs/ACT_speedup_ckpt/sim_insertion_human_e3000"


def analyze_dataset(ds_dir: Path) -> dict:
    files = sorted(ds_dir.glob("episode_*.hdf5"), key=lambda p: int(p.stem.split("_")[1]))
    qpos_list, labels_list = [], []
    for p in files:
        with h5py.File(p, "r") as f:
            qpos_list.append(f["observations/qpos"][()])
            labels_list.append(f["labels"][()] if "labels" in f else None)
    return summarize_trajectory_set(qpos_list, labels_list=labels_list)


def _fmt(v: float | int | None, fmt: str = ".1f", suffix: str = "") -> str:
    if v is None:
        return "—"
    return f"{v:{fmt}}{suffix}"


def plot_fig1(rows: list[tuple[str, dict]], out_path: Path) -> None:
    names = [r[0] for r in rows]
    stats = [r[1] for r in rows]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel (a): Motion split (stacked bar)
    only_L = np.array([s["only_L_pct"] for s in stats])
    only_R = np.array([s["only_R_pct"] for s in stats])
    both = np.array([s["both_pct"] for s in stats])
    idle = np.array([s["idle_pct"] for s in stats])

    ax = axes[0]
    ax.bar(x, only_L, label="Only Left", color="#4C78A8")
    ax.bar(x, only_R, bottom=only_L, label="Only Right", color="#F58518")
    ax.bar(x, both, bottom=only_L + only_R, label="Both Arms", color="#54A24B")
    ax.bar(x, idle, bottom=only_L + only_R + both, label="Both Idle", color="#BAB0AC")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("% of trajectory")
    ax.set_ylim(0, 105)
    ax.set_title("(a) Motion Split: Serial vs Parallel")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): |R_close - L_close| in seconds
    ax = axes[1]
    gaps = [s["grasp_gap_sec_mean"] or 0.0 for s in stats]
    bars = ax.bar(x, gaps, color=["#54A24B", "#E45756", "#4C78A8", "#F58518"])
    for b, g in zip(bars, gaps):
        ax.text(b.get_x() + b.get_width() / 2, g + 0.05, f"{g:.2f}s", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean |R_close - L_close| (s)")
    ax.set_ylim(0, max(gaps) * 1.25 + 0.1)
    ax.set_title("(b) Bimanual Grasp Lag")
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Cross-trajectory grasp timing std (frames)
    ax = axes[2]
    w = 0.35
    std_l = [s["L_close_std"] or 0.0 for s in stats]
    std_r = [s["R_close_std"] or 0.0 for s in stats]
    ax.bar(x - w / 2, std_l, width=w, label="std(L_close)", color="#4C78A8")
    ax.bar(x + w / 2, std_r, width=w, label="std(R_close)", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Timing Std (frames)")
    ax.set_title("(c) Cross-Episode Phase Variance")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Bimanual Asynchrony: Scripted vs Human Demo vs Learned Policies", fontsize=11.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_episode(ep_data: dict, out_path: Path, dt: float = 0.02) -> None:
    T = int(ep_data["T"])
    t = np.arange(T) * dt
    z_g = ep_data["z_global"]
    z_l = ep_data["z_L"]
    z_r = ep_data["z_R"]
    v_l = ep_data["vL"]
    v_r = ep_data["vR"]
    cL = ep_data["L_close"]
    cR = ep_data["R_close"]
    labels = ep_data["labels"]

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 7.2), sharex=True)

    # Row 1: z-scored entropies
    ax = axes[0]
    ax.plot(t, z_l, label="z(H_L) Left arm", color="#4C78A8", lw=1.3)
    ax.plot(t, z_r, label="z(H_R) Right arm", color="#F58518", lw=1.3)
    ax.plot(t, z_g, label="z(H_global) 14-DoF", color="#222222", lw=1.1, ls="--")
    ax.axhline(0.0, color="gray", lw=0.7, ls=":")
    asym = (z_l < 0) != (z_r < 0)
    ax.fill_between(t, -3, 3, where=asym, color="#FFD166", alpha=0.22, label="Asymmetric phase (prec_L != prec_R)")
    if cL is not None:
        ax.axvline(cL * dt, color="#4C78A8", lw=1.4, ls="-.", label=f"L_close ({cL*dt:.2f}s)")
    if cR is not None:
        ax.axvline(cR * dt, color="#F58518", lw=1.4, ls="-.", label=f"R_close ({cR*dt:.2f}s)")
    ax.set_ylim(-2.6, 2.8)
    ax.set_ylabel("Normalized Entropy (z)")
    ax.set_title(
        f"Episode {ep_data['episode']}: Global 14-DoF vs Per-Arm Action Entropy "
        f"(corr={ep_data['corr_LR']:+.2f}, asym={ep_data['asym_frac']*100:.1f}%)"
    )
    ax.legend(loc="upper right", ncol=3, fontsize=7.5)
    ax.grid(alpha=0.25)

    # Row 2: Arm speeds
    ax = axes[1]
    t_v = np.arange(len(v_l)) * dt
    ax.plot(t_v, v_l, label="Left arm speed ||dq_L||", color="#4C78A8", lw=1.2)
    ax.plot(t_v, v_r, label="Right arm speed ||dq_R||", color="#F58518", lw=1.2)
    if cL is not None:
        ax.axvline(cL * dt, color="#4C78A8", lw=1.2, ls="-.")
    if cR is not None:
        ax.axvline(cR * dt, color="#F58518", lw=1.2, ls="-.")
    ax.set_ylabel("rad / step")
    ax.set_title("Per-Arm Motion Profiles (Serial Lag & Idle)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    # Row 3: Precision masks (Global /labels vs Left vs Right)
    ax = axes[2]
    if labels is not None:
        ax.fill_between(t, 2.1, 2.9, where=(labels == 0), color="#222222", alpha=0.75, label="DemoSpeedup /labels==0 (global)")
    ax.fill_between(t, 1.1, 1.9, where=(z_l < 0), color="#4C78A8", alpha=0.8, label="Left precision (z_L < 0)")
    ax.fill_between(t, 0.1, 0.9, where=(z_r < 0), color="#F58518", alpha=0.8, label="Right precision (z_R < 0)")
    if cL is not None:
        ax.axvline(cL * dt, color="#4C78A8", lw=1.2, ls="-.")
    if cR is not None:
        ax.axvline(cR * dt, color="#F58518", lw=1.2, ls="-.")
    ax.set_yticks([0.5, 1.5, 2.5])
    ax.set_yticklabels(["Right prec", "Left prec", "Global /labels"])
    ax.set_ylim(0, 3.1)
    ax.set_xlabel("Time (s)")
    ax.set_title("Entropy Dilution (grasp missed by global) & Conservative Drag (single-arm precision)")
    ax.legend(loc="upper right", ncol=3, fontsize=7.5)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_markdown_report(
    out_md: Path,
    ds_stats: dict[str, dict],
    rollout_stats: dict[str, dict],
    rollout_succ_stats: dict[str, dict],
    entropy_res: dict | None,
) -> None:
    lines = [
        "# Verification 1: Bimanual Asynchrony & Scalar-Entropy Dilution Diagnostics",
        "",
        "## 1. Demonstrations vs Learned Policies (Motion Split & Grasp Phase)",
        "",
        "| Trajectory Set | N | Succ | Only-L | Only-R | Both | Idle | Single-Arm Share | |R_close - L_close| | std(L) / std(R) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    all_rows = [
        ("Demo: insertion_scripted", ds_stats["sim_insertion_scripted"]),
        ("Demo: insertion_human", ds_stats["sim_insertion_human"]),
        ("Demo: transfer_cube_scripted", ds_stats["sim_transfer_cube_scripted"]),
        ("Demo: transfer_cube_human", ds_stats["sim_transfer_cube_human"]),
    ]
    for name, s in rollout_stats.items():
        all_rows.append((f"Policy (all): {name}", s))
    for name, s in rollout_succ_stats.items():
        if s is not None:
            all_rows.append((f"Policy (succ>=4): {name}", s))

    for label, s in all_rows:
        succ_str = _fmt(s.get("success_rate_pct"), ".0f", "%")
        gap_str = f"{_fmt(s['grasp_gap_sec_mean'], '.2f', 's')} ({_fmt(s['grasp_gap_frames_mean'], '.1f', 'f')})"
        std_str = f"{_fmt(s['L_close_std'], '.1f')} / {_fmt(s['R_close_std'], '.1f')}"
        lines.append(
            f"| {label} | {s['n_traj']} | {succ_str} | {s['only_L_pct']:.1f}% | {s['only_R_pct']:.1f}% | "
            f"{s['both_pct']:.1f}% | {s['idle_pct']:.1f}% | **{s['single_arm_active_pct']:.1f}%** | "
            f"**{gap_str}** | {std_str} |"
        )

    if "sim_insertion_human" in ds_stats:
        h = ds_stats["sim_insertion_human"]
        lines.extend(
            [
                "",
                "### DemoSpeedup `/labels` Coupling on `sim_insertion_human`",
                f"- `/labels==0` (precision) occupies **{h.get('ent_prec_pct', 0):.1f}%** of episode, of which **only one arm is moving** in **{h.get('ent_prec_only1_pct', 0):.1f}%** of frames (conservative drag).",
                f"- `/labels==0` coverage during `L_grasp [-30,+15]`: **{ _fmt(h.get('ent_prec_at_Lg_pct'), '.1f', '%') }**; during `R_grasp [-30,+15]`: **{ _fmt(h.get('ent_prec_at_Rg_pct'), '.1f', '%') }**.",
            ]
        )

    if entropy_res is not None:
        es = entropy_res["summary"]
        lines.extend(
            [
                "",
                "## 2. Per-Arm Entropy Decomposition (`H_global` 14-DoF vs `H_L` 7-DoF vs `H_R` 7-DoF)",
                "",
                f"- Episodes evaluated: **{es['num_episodes']}** (`sim_insertion_human`)",
                f"- Mean Pearson `corr(z_L, z_R)`: **{es['corr_LR_mean']:+.3f}**",
                f"- Mean asymmetric precision conflict (`(z_L<0) != (z_R<0)`): **{es['asym_frac_mean_pct']:.1f}%** of frames",
                f"- **Left grasp dilution** (active `z_L<0` yet `/labels==1` casual): **{ _fmt(es['dil_L_mean_pct'], '.1f', '%') }**",
                f"- **Right grasp dilution** (active `z_R<0` yet `/labels==1` casual): **{ _fmt(es['dil_R_mean_pct'], '.1f', '%') }**",
                f"- **Single-arm precision drag** (`/labels==0` while only one arm moves): **{es['drag_only1_mean_pct']:.1f}%**",
                "",
                "## 3. Plots",
                "- `experiments/bimanual_v1/plots/fig1_demo_vs_policy_async.png`",
                "- `experiments/bimanual_v1/plots/fig2_per_arm_entropy_ep0.png` (and `ep1`, `ep2`)",
            ]
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_rollouts", type=int, default=20)
    ap.add_argument("--num_entropy_eps", type=int, default=10)
    ap.add_argument("--act_ckpt", default=DEFAULT_ACT_CKPT)
    ap.add_argument("--ds_ckpt", default=DEFAULT_DS_CKPT)
    ap.add_argument("--skip_rollouts", action="store_true")
    ap.add_argument("--skip_entropy", action="store_true")
    args = ap.parse_args()

    out_cache = ROOT / "data" / "outputs" / "bimanual" / "v1_diag"
    out_exp = ROOT / "experiments" / "bimanual_v1"
    out_plots = out_exp / "plots"

    print("=== [1/3] Analyzing demonstration datasets ===", flush=True)
    ds_names = [
        "sim_insertion_scripted",
        "sim_insertion_human",
        "sim_transfer_cube_scripted",
        "sim_transfer_cube_human",
    ]
    ds_stats = {}
    for name in ds_names:
        ds_stats[name] = analyze_dataset(ROOT / "data" / name)
        s = ds_stats[name]
        print(
            f"  {name:28s} | single_share={s['single_arm_active_pct']:4.1f}% | "
            f"both={s['both_pct']:4.1f}% | gap={_fmt(s['grasp_gap_sec_mean'], '.2f', 's')} | "
            f"std(L/R)=({_fmt(s['L_close_std'], '.1f')}/{_fmt(s['R_close_std'], '.1f')})",
            flush=True,
        )

    print("\n=== [2/3] Evaluating policy rollouts (ACT vs DemoSpeedup) ===", flush=True)
    rollout_specs = [
        ("full_act", args.act_ckpt, False),
        ("demospeedup", args.ds_ckpt, True),
    ]
    rollout_stats, rollout_succ_stats = {}, {}
    for name, ckpt_dir, hg in rollout_specs:
        cache_path = out_cache / f"rollouts_{name}.npz"
        if args.skip_rollouts and cache_path.exists():
            z = np.load(cache_path, allow_pickle=True)
            res = {
                "qpos_trajs": list(z["qpos_trajs"]),
                "reward_trajs": list(z["reward_trajs"]),
                "max_rewards": z["max_rewards"],
            }
            print(f"  Loaded cached rollouts from {cache_path}", flush=True)
        else:
            res = rollout_insertion_policy(
                ckpt_dir,
                high_gain=hg,
                num_rollouts=args.num_rollouts,
                label=name,
                out_npz=cache_path,
            )
        rollout_stats[name] = summarize_trajectory_set(res["qpos_trajs"], rewards_list=res["reward_trajs"])
        succ_idx = [i for i, mr in enumerate(res["max_rewards"]) if int(mr) >= 4]
        rollout_succ_stats[name] = (
            summarize_trajectory_set(
                [res["qpos_trajs"][i] for i in succ_idx],
                rewards_list=[res["reward_trajs"][i] for i in succ_idx],
            )
            if succ_idx
            else None
        )

    print("\n=== [3/3] Decomposing DemoSpeedup 14-DoF Entropy into (H_L, H_R) ===", flush=True)
    ent_cache = out_cache / "per_arm_entropy.npz"
    if args.skip_entropy and ent_cache.exists():
        z = np.load(ent_cache, allow_pickle=True)
        entropy_res = {"episodes": list(z["episodes"]), "summary": z["summary"].item()}
        print(f"  Loaded cached per-arm entropy from {ent_cache}", flush=True)
    else:
        entropy_res = compute_per_arm_entropy(
            args.act_ckpt,
            ROOT / "data" / "sim_insertion_human",
            num_episodes=args.num_entropy_eps,
            out_npz=ent_cache,
        )

    plot_fig1(
        [
            ("Scripted Demo", ds_stats["sim_insertion_scripted"]),
            ("Human Demo", ds_stats["sim_insertion_human"]),
            ("ACT Policy", rollout_stats["full_act"]),
            ("DemoSpeedup", rollout_stats["demospeedup"]),
        ],
        out_plots / "fig1_demo_vs_policy_async.png",
    )
    for ep_d in entropy_res["episodes"][:3]:
        plot_fig2_episode(ep_d, out_plots / f"fig2_per_arm_entropy_ep{ep_d['episode']}.png")

    report_path = out_exp / "v1_diagnostics.md"
    write_markdown_report(report_path, ds_stats, rollout_stats, rollout_succ_stats, entropy_res)
    print(f"\nDone! Report written to {report_path}", flush=True)
    print(f"Plots written to {out_plots}", flush=True)


if __name__ == "__main__":
    main()
