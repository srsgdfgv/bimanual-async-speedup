#!/usr/bin/env python3
"""Build per-arm anti-dilution labels (Option 1) and audit label quality across 50 episodes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import hdbscan
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "third_party", ROOT / "third_party" / "act"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bimanual.metrics import arm_motion_masks  # noqa: E402
from bimanual.per_arm_entropy import compute_per_arm_entropy  # noqa: E402

DEFAULT_CKPT_DIR = "/home/lee/projects/demospeedup/aloha/data/outputs/ACT_ckpt/sim_insertion_human_e3000"
DEFAULT_DATASET_DIR = "/home/lee/projects/demospeedup/aloha/data/sim_insertion_human"


def _zscore(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    s = float(np.std(arr))
    return (arr - float(np.mean(arr))) / (s if s > 1e-8 else 1.0)


def _hdbscan_labels(z_curve: np.ndarray, init_casual_frames: int = 50) -> np.ndarray:
    """Replicate DemoSpeedup's HDBSCAN clustering (0 = precision, 1 = casual)."""
    T = len(z_curve)
    idx_norm = _zscore(np.arange(T, dtype=np.float64))
    z_norm = _zscore(z_curve)
    X = np.stack((idx_norm, z_norm), axis=-1)

    clusterer = hdbscan.HDBSCAN(min_cluster_size=5)
    clusterer.fit(X)
    initial_labels = clusterer.labels_.copy()
    initial_labels[:init_casual_frames] = -1

    unique_labels = np.unique(initial_labels[initial_labels >= 0])
    refined_labels = np.full_like(initial_labels, -1)
    for label in unique_labels:
        cluster_points = X[initial_labels == label]
        if float(np.mean(cluster_points[:, 1] < 0)) > 0.0:
            refined_labels[initial_labels == label] = 0
        else:
            refined_labels[initial_labels == label] = -1
    return np.abs(refined_labels).astype(np.int64)


def _budget_matched_min_labels(
    z_l: np.ndarray,
    z_r: np.ndarray,
    orig_labels: np.ndarray,
    smooth_win: int = 11,
    init_casual_frames: int = 50,
) -> np.ndarray:
    """Select the lowest-k_prec frames on smoothed min(z_L, z_R), matching DemoSpeedup's precision count."""
    T = len(orig_labels)
    score = np.minimum(np.asarray(z_l, dtype=np.float64), np.asarray(z_r, dtype=np.float64))
    w = max(1, int(smooth_win))
    if w > 1:
        pad_l = w // 2
        pad_r = w - 1 - pad_l
        smoothed = np.convolve(
            np.pad(score, (pad_l, pad_r), mode="edge"),
            np.ones(w, dtype=np.float64) / w,
            mode="valid",
        )
    else:
        smoothed = score

    avail = max(0, T - init_casual_frames)
    k_prec = int((np.asarray(orig_labels) == 0).sum())
    k_prec = max(0, min(k_prec, avail))

    labels = np.ones(T, dtype=np.int64)
    if k_prec > 0:
        cand = smoothed[init_casual_frames:]
        chosen = np.argsort(cand, kind="stable")[:k_prec]
        labels[init_casual_frames + chosen] = 0
    return labels


def _long_idle_mask(active_mask: np.ndarray, min_run: int = 10) -> np.ndarray:
    """Return True only on contiguous idle runs of length >= min_run (preserves fine micro-pauses)."""
    T = len(active_mask)
    out = np.zeros(T, dtype=bool)
    i = 0
    while i < T:
        if active_mask[i]:
            i += 1
            continue
        j = i
        while j < T and (not active_mask[j]):
            j += 1
        if j - i >= min_run:
            out[i:j] = True
        i = j
    return out


def _select_pre_end_matched(
    score: np.ndarray,
    orig_labels: np.ndarray,
    t_end: int,
    smooth_win: int = 11,
    init_casual_frames: int = 50,
) -> np.ndarray:
    """Match exact precision count inside [0, t_end) while keeping trailing [t_end:] identical to orig_labels."""
    w = max(1, int(smooth_win))
    clipped = np.clip(np.asarray(score, dtype=np.float64), -5.0, 3.0)
    if w > 1:
        pad_l = w // 2
        pad_r = w - 1 - pad_l
        smoothed = np.convolve(
            np.pad(clipped, (pad_l, pad_r), mode="edge"),
            np.ones(w, dtype=np.float64) / w,
            mode="valid",
        )
    else:
        smoothed = clipped

    labels = np.asarray(orig_labels, dtype=np.int64).copy()
    k_pre = int((labels[:t_end] == 0).sum())
    labels[:t_end] = 1
    avail = max(0, t_end - init_casual_frames)
    k = max(0, min(k_pre, avail))
    if k > 0:
        chosen = np.argsort(smoothed[init_casual_frames:t_end], kind="stable")[:k]
        labels[init_casual_frames + chosen] = 0
    return labels


def _audit_label_method(
    label_seq_list: list[np.ndarray],
    episodes: list[dict],
) -> dict[str, float]:
    prec_fracs, l_covs, r_covs, ins_covs, switch_rates = [], [], [], [], []
    for lbl, ep in zip(label_seq_list, episodes):
        T = len(lbl)
        prec = lbl == 0
        prec_fracs.append(float(prec.mean() * 100.0))
        switch_rates.append(float((lbl[1:] != lbl[:-1]).mean()) if T > 1 else 0.0)

        cL = ep.get("L_close")
        cR = ep.get("R_close")
        if cL is not None:
            wL = slice(max(0, int(cL) - 30), min(T, int(cL) + 15))
            if wL.stop > wL.start:
                l_covs.append(float(prec[wL].mean() * 100.0))
        if cR is not None:
            wR = slice(max(0, int(cR) - 30), min(T, int(cR) + 15))
            if wR.stop > wR.start:
                r_covs.append(float(prec[wR].mean() * 100.0))
        if cL is not None and cR is not None:
            ins_start = max(int(cL), int(cR))
            ins_end = T - 50
            if ins_end > ins_start:
                ins_covs.append(float(prec[ins_start:ins_end].mean() * 100.0))

    return {
        "precision_pct": float(np.mean(prec_fracs)),
        "l_grasp_cov_pct": float(np.mean(l_covs)) if l_covs else 0.0,
        "r_grasp_cov_pct": float(np.mean(r_covs)) if r_covs else 0.0,
        "insertion_cov_pct": float(np.mean(ins_covs)) if ins_covs else 0.0,
        "switch_rate": float(np.mean(switch_rates)),
    }


def _select_dilution_case(episodes: list[dict]) -> int:
    best_idx = 0
    best_dil = -1.0
    for idx, ep in enumerate(episodes):
        cL, cR = ep.get("L_close"), ep.get("R_close")
        dil_L = ep.get("dil_L")
        if cL is not None and cR is not None and cL < cR and dil_L is not None:
            if float(dil_L) > best_dil:
                best_dil = float(dil_L)
                best_idx = idx
    if best_dil < 0:
        for idx, ep in enumerate(episodes):
            dil_L = ep.get("dil_L")
            if dil_L is not None and float(dil_L) > best_dil:
                best_dil = float(dil_L)
                best_idx = idx
    return best_idx


def _plot_dilution_case(
    ep: dict,
    lbl_orig: np.ndarray,
    lbl_bm: np.ndarray,
    lbl_hdb: np.ndarray,
    out_path: Path,
) -> None:
    T = int(ep["T"])
    t_arr = np.arange(T)
    vL = np.asarray(ep["vL"], dtype=np.float64)
    vR = np.asarray(ep["vR"], dtype=np.float64)
    zL = np.asarray(ep["z_L"], dtype=np.float64)
    zR = np.asarray(ep["z_R"], dtype=np.float64)
    zg = np.asarray(ep["z_global"], dtype=np.float64)
    cL = ep.get("L_close")
    cR = ep.get("R_close")

    fig, axes = plt.subplots(3, 1, figsize=(12.0, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35, 0.75]})

    # Panel 1: Joint speeds & grasp events
    ax = axes[0]
    ax.plot(np.arange(len(vL)), vL, color="#4C78A8", lw=1.4, label="Left arm speed ||dq_L||")
    ax.plot(np.arange(len(vR)), vR, color="#F58518", lw=1.4, label="Right arm speed ||dq_R||")
    if cL is not None:
        ax.axvline(int(cL), color="#4C78A8", ls="--", lw=1.4, label=f"L_close = {int(cL)}")
    if cR is not None:
        ax.axvline(int(cR), color="#F58518", ls="--", lw=1.4, label=f"R_close = {int(cR)}")
    ax.set_ylabel("Speed (rad/step)")
    dil_str = f"{ep['dil_L']*100:.0f}%" if ep.get("dil_L") is not None else "N/A"
    ax.set_title(
        f"Per-Arm Entropy Dilution Case Study (Episode {ep['episode']}, dil_L={dil_str}, "
        f"corr(z_L,z_R)={ep['corr_LR']:+.2f})"
    )
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel 2: Normalized action entropies + shaded dilution region
    ax = axes[1]
    ax.axhline(0.0, color="#555555", ls=":", lw=1.0)
    ax.plot(t_arr, zL, color="#4C78A8", lw=1.5, label="z_L (Left 7-DoF)")
    ax.plot(t_arr, zR, color="#F58518", lw=1.5, label="z_R (Right 7-DoF)")
    ax.plot(t_arr, zg, color="#222222", lw=1.6, alpha=0.85, label="z_global (14-DoF)")
    diluted = (zL < 0.0) & (lbl_orig == 1)
    if np.any(diluted):
        ymin = float(min(zL.min(), zR.min(), zg.min()) - 0.25)
        ymax = float(max(zL.max(), zR.max(), zg.max()) + 0.25)
        ax.fill_between(
            t_arr,
            ymin,
            ymax,
            where=diluted,
            color="#E45756",
            alpha=0.18,
            label="Diluted Left precision (z_L < 0, global=casual)",
        )
        ax.set_ylim(ymin, ymax)
    if cL is not None:
        ax.axvline(int(cL), color="#4C78A8", ls="--", lw=1.2)
    if cR is not None:
        ax.axvline(int(cR), color="#F58518", ls="--", lw=1.2)
    ax.set_ylabel("Entropy z-score")
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel 3: Precision (0=teal) vs Casual (1=light gray) ribbons
    ax = axes[2]
    ribbons = [
        ("Original DemoSpeedup", lbl_orig),
        ("Per-Arm Budget-Matched", lbl_bm),
        ("Per-Arm HDBSCAN-Min", lbl_hdb),
    ]
    for row_idx, (name, lbl) in enumerate(ribbons):
        prec = lbl == 0
        ax.broken_barh(
            [(0, T)],
            (row_idx + 0.15, 0.7),
            facecolors="#EAECEF",
            edgecolors="none",
        )
        # Group contiguous precision runs
        idx = 0
        spans = []
        while idx < T:
            if not prec[idx]:
                idx += 1
                continue
            j = idx
            while j < T and prec[j]:
                j += 1
            spans.append((idx, j - idx))
            idx = j
        if spans:
            ax.broken_barh(spans, (row_idx + 0.15, 0.7), facecolors="#2A9D8F", edgecolors="none")
    if cL is not None:
        ax.axvline(int(cL), color="#4C78A8", ls="--", lw=1.2)
    if cR is not None:
        ax.axvline(int(cR), color="#F58518", ls="--", lw=1.2)
    ax.set_yticks([0.5, 1.5, 2.5])
    ax.set_yticklabels([r[0] for r in ribbons], fontsize=9)
    ax.set_ylim(0, 3)
    ax.set_xlim(0, T)
    ax.set_xlabel("Timestep (teal = Precision 2x keep, gray = Casual 4x downsample)")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_label_audit(audit_rows: list[tuple[str, dict[str, float]]], out_path: Path) -> None:
    names = [r[0] for r in audit_rows]
    stats = [r[1] for r in audit_rows]
    colors = ["#7F7F7F", "#2A9D8F", "#4C78A8"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Left panel: Critical phase precision coverage %
    ax = axes[0]
    metrics = [
        ("L_grasp [-30,+15]", "l_grasp_cov_pct"),
        ("R_grasp [-30,+15]", "r_grasp_cov_pct"),
        ("Insertion Phase", "insertion_cov_pct"),
    ]
    x = np.arange(len(metrics))
    width = 0.25
    for idx, (name, st, col) in enumerate(zip(names, stats, colors)):
        vals = [st[k] for _, k in metrics]
        bars = ax.bar(x + (idx - 1) * width, vals, width=width, label=name, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Precision Label Coverage (%)")
    ax.set_title("(a) Key Phase Precision Coverage (50 Demos)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Right panel: Total precision budget % & label switch rate
    ax = axes[1]
    x2 = np.arange(len(names))
    w2 = 0.35
    budgets = [st["precision_pct"] for st in stats]
    switches = [st["switch_rate"] * 100.0 for st in stats]
    b1 = ax.bar(x2 - w2 / 2, budgets, width=w2, color="#2A9D8F", label="Precision Budget (% frames)")
    b2 = ax.bar(x2 + w2 / 2, switches, width=w2, color="#E45756", label="Label Switch Rate (%)")
    for b, v in zip(b1, budgets):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    for b, v in zip(b2, switches):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(names, fontsize=8.8)
    ax.set_ylim(0, max(max(budgets), max(switches)) + 14.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Budget Conservation & Switching Stability")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=DEFAULT_CKPT_DIR)
    ap.add_argument("--ckpt_name", default="policy_last.ckpt")
    ap.add_argument("--dataset_dir", default=DEFAULT_DATASET_DIR)
    ap.add_argument("--num_episodes", type=int, default=50)
    ap.add_argument("--entropy_npz", default="data/outputs/bimanual/option1/per_arm_entropy_50ep.npz")
    ap.add_argument("--out_labels_npz", default="data/outputs/bimanual/option1/per_arm_labels_50ep.npz")
    ap.add_argument("--plot_dir", default="data/outputs/bimanual/option1/plots")
    ap.add_argument("--smooth_win", type=int, default=11)
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    ent_path = Path(args.entropy_npz)
    need_compute = args.recompute or not ent_path.exists()
    episodes: list[dict] = []
    summary: dict = {}

    if not need_compute:
        loaded = np.load(ent_path, allow_pickle=True)
        episodes = list(loaded["episodes"])
        summary = loaded["summary"].item() if "summary" in loaded else {}
        if len(episodes) < args.num_episodes:
            print(
                f"[build_per_arm_labels] cached {ent_path} has only {len(episodes)} < {args.num_episodes} eps -> recomputing",
                flush=True,
            )
            need_compute = True
        else:
            episodes = episodes[: args.num_episodes]
            print(f"[build_per_arm_labels] loaded cached entropy for {len(episodes)} eps from {ent_path}", flush=True)

    if need_compute:
        res = compute_per_arm_entropy(
            args.ckpt_dir,
            args.dataset_dir,
            num_episodes=args.num_episodes,
            ckpt_name=args.ckpt_name,
            out_npz=ent_path,
        )
        episodes = res["episodes"]
        summary = res["summary"]

    lbl_orig_list, lbl_bm_list, lbl_hdb_min_list, lbl_hdb_union_list = [], [], [], []
    lbl_global_idle_gated_list, lbl_perarm_active_gated_list = [], []
    L_close_arr, R_close_arr, dil_L_arr, dil_R_arr = [], [], [], []
    dataset_dir = Path(args.dataset_dir)

    for ep in episodes:
        z_l = np.asarray(ep["z_L"], dtype=np.float64)
        z_r = np.asarray(ep["z_R"], dtype=np.float64)
        z_g = np.asarray(ep["z_global"], dtype=np.float64)
        if ep.get("labels") is None:
            lbl_orig = _hdbscan_labels(z_g, init_casual_frames=50)
        else:
            lbl_orig = np.asarray(ep["labels"], dtype=np.int64)
        lbl_bm = _budget_matched_min_labels(z_l, z_r, lbl_orig, smooth_win=args.smooth_win, init_casual_frames=50)
        lbl_hdb_min = _hdbscan_labels(np.minimum(z_l, z_r), init_casual_frames=50)
        lbl_hdb_union = np.minimum(_hdbscan_labels(z_l, 50), _hdbscan_labels(z_r, 50))

        # Stage-2 active-arm gated labels (strict equal PreEndLen budget inside [0, t_end))
        ep_hdf5 = dataset_dir / f"episode_{int(ep['episode'])}.hdf5"
        with h5py.File(ep_hdf5, "r") as f:
            qpos = f["/observations/qpos"][()]
        m = arm_motion_masks(qpos)
        mL = np.concatenate([m["mL"], [False]])
        mR = np.concatenate([m["mR"], [False]])
        act_idx = np.flatnonzero(mL | mR)
        t_end = min(len(lbl_orig), int(act_idx[-1]) + 15) if len(act_idx) else len(lbl_orig)
        actL = ~_long_idle_mask(mL, min_run=10)
        actR = ~_long_idle_mask(mR, min_run=10)

        s_global_gated = z_g.copy()
        s_global_gated[(~actL) & (~actR)] = 3.0
        lbl_global_idle = _select_pre_end_matched(
            s_global_gated, lbl_orig, t_end, smooth_win=args.smooth_win, init_casual_frames=50
        )

        s_perarm_gated = np.full(len(lbl_orig), 3.0, dtype=np.float64)
        s_perarm_gated[actL & actR] = np.minimum(z_l[actL & actR], z_r[actL & actR])
        s_perarm_gated[actL & (~actR)] = z_l[actL & (~actR)]
        s_perarm_gated[(~actL) & actR] = z_r[(~actL) & actR]
        lbl_perarm_active = _select_pre_end_matched(
            s_perarm_gated, lbl_orig, t_end, smooth_win=args.smooth_win, init_casual_frames=50
        )

        lbl_orig_list.append(lbl_orig)
        lbl_bm_list.append(lbl_bm)
        lbl_hdb_min_list.append(lbl_hdb_min)
        lbl_hdb_union_list.append(lbl_hdb_union)
        lbl_global_idle_gated_list.append(lbl_global_idle)
        lbl_perarm_active_gated_list.append(lbl_perarm_active)

        L_close_arr.append(-1 if ep.get("L_close") is None else int(ep["L_close"]))
        R_close_arr.append(-1 if ep.get("R_close") is None else int(ep["R_close"]))
        dil_L_arr.append(np.nan if ep.get("dil_L") is None else float(ep["dil_L"]))
        dil_R_arr.append(np.nan if ep.get("dil_R") is None else float(ep["dil_R"]))

    def _pack(seq_list: list[np.ndarray]) -> np.ndarray:
        lengths = {len(s) for s in seq_list}
        if len(lengths) == 1:
            return np.stack(seq_list, axis=0).astype(np.int64)
        return np.array(seq_list, dtype=object)

    out_labels_path = Path(args.out_labels_npz)
    out_labels_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_labels_path,
        labels_orig=_pack(lbl_orig_list),
        labels_budget_matched=_pack(lbl_bm_list),
        labels_hdbscan_min=_pack(lbl_hdb_min_list),
        labels_hdbscan_union=_pack(lbl_hdb_union_list),
        labels_global_idle_gated=_pack(lbl_global_idle_gated_list),
        labels_perarm_active_gated=_pack(lbl_perarm_active_gated_list),
        L_close=np.asarray(L_close_arr, dtype=np.int64),
        R_close=np.asarray(R_close_arr, dtype=np.int64),
        dil_L=np.asarray(dil_L_arr, dtype=np.float32),
        dil_R=np.asarray(dil_R_arr, dtype=np.float32),
        smooth_win=np.array(args.smooth_win, dtype=np.int64),
        summary=np.array(summary, dtype=object),
    )

    methods = [
        ("labels_orig", lbl_orig_list),
        ("labels_budget_matched", lbl_bm_list),
        ("labels_hdbscan_min", lbl_hdb_min_list),
        ("labels_hdbscan_union", lbl_hdb_union_list),
        ("labels_global_idle_gated", lbl_global_idle_gated_list),
        ("labels_perarm_active_gated", lbl_perarm_active_gated_list),
    ]
    audit_map = {name: _audit_label_method(seq, episodes) for name, seq in methods}

    lines = [
        f"=== 50-Episode Entropy & Label Quality Audit (N={len(episodes)}, smooth_win={args.smooth_win}) ===",
    ]
    if summary:
        dil_l_v = summary.get("dil_L_mean_pct")
        dil_r_v = summary.get("dil_R_mean_pct")
        dil_l_str = f"{dil_l_v:.1f}%" if dil_l_v is not None else "N/A"
        dil_r_str = f"{dil_r_v:.1f}%" if dil_r_v is not None else "N/A"
        lines.append(
            f"  Entropy stats: corr(zL,zR)={summary.get('corr_LR_mean', float('nan')):+.3f} | "
            f"asym={summary.get('asym_frac_mean_pct', float('nan')):.1f}% | "
            f"dil_L={dil_l_str} | dil_R={dil_r_str} | "
            f"drag_only1={summary.get('drag_only1_mean_pct', float('nan')):.1f}%"
        )
    header = f"  {'Method':<22s} | {'Prec %':>7s} | {'L_grasp %':>9s} | {'R_grasp %':>9s} | {'Insert %':>8s} | {'SwitchRate':>10s}"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for name, _ in methods:
        st = audit_map[name]
        lines.append(
            f"  {name:<22s} | {st['precision_pct']:6.1f}% | {st['l_grasp_cov_pct']:8.1f}% | "
            f"{st['r_grasp_cov_pct']:8.1f}% | {st['insertion_cov_pct']:7.1f}% | {st['switch_rate']:10.4f}"
        )
    report = "\n".join(lines)
    print("\n" + report + "\n", flush=True)

    plot_dir = Path(args.plot_dir)
    audit_txt_path = plot_dir.parent / "label_audit_summary.txt"
    audit_txt_path.parent.mkdir(parents=True, exist_ok=True)
    audit_txt_path.write_text(report + "\n", encoding="utf-8")

    case_idx = _select_dilution_case(episodes)
    _plot_dilution_case(
        episodes[case_idx],
        lbl_orig_list[case_idx],
        lbl_bm_list[case_idx],
        lbl_hdb_min_list[case_idx],
        plot_dir / "per_arm_entropy_dilution_case.png",
    )
    _plot_label_audit(
        [
            ("Original\nDemoSpeedup", audit_map["labels_orig"]),
            ("Per-Arm\nBudget-Matched", audit_map["labels_budget_matched"]),
            ("Per-Arm\nHDBSCAN-Min", audit_map["labels_hdbscan_min"]),
        ],
        plot_dir / "per_arm_label_audit_50ep.png",
    )
    print(f"[build_per_arm_labels] saved labels -> {out_labels_path}", flush=True)
    print(f"[build_per_arm_labels] saved audit  -> {audit_txt_path}", flush=True)
    print(f"[build_per_arm_labels] saved plots  -> {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
