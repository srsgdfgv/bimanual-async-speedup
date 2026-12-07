"""Bimanual temporal asynchrony, serial-idle, and grasp-phase diagnostics.

Works uniformly on recorded demonstrations and closed-loop policy rollouts.
"""

from __future__ import annotations

import numpy as np


def arm_motion_masks(
    qpos: np.ndarray,
    v_thresh: float = 0.004,
    g_thresh: float = 0.005,
) -> dict[str, np.ndarray | float | int]:
    """Compute per-arm joint speeds and active motion masks from 14-D qpos (T, 14)."""
    q = np.asarray(qpos, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 14 or len(q) < 2:
        raise ValueError(f"Expected qpos shape (T>=2, 14), got {q.shape}")

    vL = np.linalg.norm(np.diff(q[:, :6], axis=0), axis=-1)
    vR = np.linalg.norm(np.diff(q[:, 7:13], axis=0), axis=-1)
    dgL = np.abs(np.diff(q[:, 6]))
    dgR = np.abs(np.diff(q[:, 13]))

    mL = (vL > v_thresh) | (dgL > g_thresh)
    mR = (vR > v_thresh) | (dgR > g_thresh)

    only_L = float((mL & ~mR).mean())
    only_R = float((~mL & mR).mean())
    both = float((mL & mR).mean())
    idle = float((~mL & ~mR).mean())
    active = 1.0 - idle
    single_arm_active_share = float((only_L + only_R) / active) if active > 1e-8 else 0.0

    active_idx = np.flatnonzero(mL | mR)
    trailing_idle = int(len(mL) - int(active_idx[-1]) - 1) if len(active_idx) else int(len(mL))

    return {
        "vL": vL,
        "vR": vR,
        "dgL": dgL,
        "dgR": dgR,
        "mL": mL,
        "mR": mR,
        "only_L": only_L,
        "only_R": only_R,
        "both": both,
        "idle": idle,
        "single_arm_active_share": single_arm_active_share,
        "trailing_idle": trailing_idle,
    }


def detect_grasp_frames(
    qpos: np.ndarray,
    min_drop: float = -0.01,
    min_stroke_drop: float = 0.08,
    min_pre_open: float = 0.65,
) -> tuple[int | None, int | None]:
    """Detect the first genuine gripper closing frame (L_close, R_close), or None if absent."""
    q = np.asarray(qpos, dtype=np.float64)
    out: list[int | None] = []
    for col in (6, 13):
        g = q[:, col]
        dg = np.diff(g)
        if len(dg) == 0:
            out.append(None)
            continue

        chosen: int | None = None
        neg = dg < min_drop
        i = 0
        while i < len(neg):
            if not neg[i]:
                i += 1
                continue
            j = i
            while j < len(neg) and neg[j]:
                j += 1
            cand = i + int(np.argmin(dg[i:j]))
            lo, hi = max(0, cand - 40), min(len(g), cand + 40)
            pre_max = float(np.max(g[lo : cand + 1]))
            stroke_drop = pre_max - float(np.min(g[cand:hi]))
            if pre_max > min_pre_open and stroke_drop >= min_stroke_drop:
                chosen = cand
                break
            i = j

        if chosen is None:
            cand = int(np.argmin(dg))
            lo, hi = max(0, cand - 40), min(len(g), cand + 40)
            stroke_drop = float(np.max(g[lo : cand + 1]) - np.min(g[cand:hi]))
            if dg[cand] < min_drop and stroke_drop >= min_stroke_drop:
                chosen = cand

        out.append(chosen)
    return out[0], out[1]


def first_active_frame(mask: np.ndarray, min_run: int = 3) -> int:
    """First frame index where `mask` stays active for `min_run` frames (fallback 0)."""
    m = np.asarray(mask, dtype=bool)
    if len(m) < min_run:
        idx = np.flatnonzero(m)
        return int(idx[0]) if len(idx) else 0
    for i in range(len(m) - min_run + 1):
        if np.all(m[i : i + min_run]):
            return int(i)
    idx = np.flatnonzero(m)
    return int(idx[0]) if len(idx) else 0


def summarize_trajectory_set(
    qpos_list: list[np.ndarray],
    labels_list: list[np.ndarray] | None = None,
    rewards_list: list[np.ndarray] | None = None,
    dt: float = 0.02,
    v_thresh: float = 0.004,
    g_thresh: float = 0.005,
) -> dict[str, float | int | None]:
    """Aggregate bimanual motion, grasp-phase timing, and optional DemoSpeedup /labels stats."""
    only_L_l, only_R_l, both_l, idle_l, single_share_l, trail_l = [], [], [], [], [], []
    lengths = []
    cL_valid, cR_valid, paired_gaps = [], [], []
    l_before_r = 0

    prec_frac_l, prec_only1_l, cas_only1_l = [], [], []
    prec_at_Lg_l, prec_at_Rg_l = [], []
    vL_at_Lg_l, vR_at_Lg_l, vL_at_Rg_l, vR_at_Rg_l = [], [], [], []

    for idx, qpos in enumerate(qpos_list):
        lengths.append(len(qpos))
        info = arm_motion_masks(qpos, v_thresh=v_thresh, g_thresh=g_thresh)
        only_L_l.append(info["only_L"])
        only_R_l.append(info["only_R"])
        both_l.append(info["both"])
        idle_l.append(info["idle"])
        single_share_l.append(info["single_arm_active_share"])
        trail_l.append(info["trailing_idle"])

        cL, cR = detect_grasp_frames(qpos)
        if cL is not None:
            cL_valid.append(cL)
            s1, e1 = max(0, cL - 30), min(len(info["vL"]), cL + 15)
            vL_at_Lg_l.append(float(info["vL"][s1:e1].mean()))
            vR_at_Lg_l.append(float(info["vR"][s1:e1].mean()))
        if cR is not None:
            cR_valid.append(cR)
            s2, e2 = max(0, cR - 30), min(len(info["vL"]), cR + 15)
            vL_at_Rg_l.append(float(info["vL"][s2:e2].mean()))
            vR_at_Rg_l.append(float(info["vR"][s2:e2].mean()))
        if cL is not None and cR is not None:
            paired_gaps.append(abs(cR - cL))
            if cL < cR:
                l_before_r += 1

        if labels_list is not None and labels_list[idx] is not None:
            lab = np.asarray(labels_list[idx])[: len(info["mL"])]
            prec = lab == 0
            cas = lab == 1
            prec_frac_l.append(float(prec.mean()))
            xor_arm = info["mL"] ^ info["mR"]
            if prec.sum() > 0:
                prec_only1_l.append(float((prec & xor_arm).sum() / prec.sum()))
            if cas.sum() > 0:
                cas_only1_l.append(float((cas & xor_arm).sum() / cas.sum()))
            if cL is not None:
                s1, e1 = max(0, cL - 30), min(len(lab), cL + 15)
                prec_at_Lg_l.append(float((lab[s1:e1] == 0).mean()))
            if cR is not None:
                s2, e2 = max(0, cR - 30), min(len(lab), cR + 15)
                prec_at_Rg_l.append(float((lab[s2:e2] == 0).mean()))

    summary: dict[str, float | int | None] = {
        "n_traj": len(qpos_list),
        "mean_len": float(np.mean(lengths)) if lengths else 0.0,
        "only_L_pct": float(np.mean(only_L_l) * 100.0) if only_L_l else 0.0,
        "only_R_pct": float(np.mean(only_R_l) * 100.0) if only_R_l else 0.0,
        "both_pct": float(np.mean(both_l) * 100.0) if both_l else 0.0,
        "idle_pct": float(np.mean(idle_l) * 100.0) if idle_l else 0.0,
        "single_arm_active_pct": float(np.mean(single_share_l) * 100.0) if single_share_l else 0.0,
        "trailing_idle_frames": float(np.mean(trail_l)) if trail_l else 0.0,
        "n_L_grasp": len(cL_valid),
        "n_R_grasp": len(cR_valid),
        "n_both_grasp": len(paired_gaps),
        "L_close_mean": float(np.mean(cL_valid)) if cL_valid else None,
        "L_close_std": float(np.std(cL_valid)) if cL_valid else None,
        "R_close_mean": float(np.mean(cR_valid)) if cR_valid else None,
        "R_close_std": float(np.std(cR_valid)) if cR_valid else None,
        "grasp_gap_frames_mean": float(np.mean(paired_gaps)) if paired_gaps else None,
        "grasp_gap_frames_median": float(np.median(paired_gaps)) if paired_gaps else None,
        "grasp_gap_sec_mean": float(np.mean(paired_gaps) * dt) if paired_gaps else None,
        "L_before_R_count": int(l_before_r),
        "vL_at_Lg": float(np.mean(vL_at_Lg_l)) if vL_at_Lg_l else None,
        "vR_at_Lg": float(np.mean(vR_at_Lg_l)) if vR_at_Lg_l else None,
        "vL_at_Rg": float(np.mean(vL_at_Rg_l)) if vL_at_Rg_l else None,
        "vR_at_Rg": float(np.mean(vR_at_Rg_l)) if vR_at_Rg_l else None,
    }

    if prec_frac_l:
        summary["ent_prec_pct"] = float(np.mean(prec_frac_l) * 100.0)
        summary["ent_prec_only1_pct"] = float(np.mean(prec_only1_l) * 100.0) if prec_only1_l else 0.0
        summary["ent_cas_only1_pct"] = float(np.mean(cas_only1_l) * 100.0) if cas_only1_l else 0.0
        summary["ent_prec_at_Lg_pct"] = float(np.mean(prec_at_Lg_l) * 100.0) if prec_at_Lg_l else None
        summary["ent_prec_at_Rg_pct"] = float(np.mean(prec_at_Rg_l) * 100.0) if prec_at_Rg_l else None

    if rewards_list is not None:
        max_r = [int(np.max(r)) if len(r) else 0 for r in rewards_list]
        summary["success_rate_pct"] = float(np.mean([m >= 4 for m in max_r]) * 100.0)
        summary["reward_ge3_pct"] = float(np.mean([m >= 3 for m in max_r]) * 100.0)
        summary["reward_ge1_pct"] = float(np.mean([m >= 1 for m in max_r]) * 100.0)
        summary["mean_return"] = float(np.mean([float(np.sum(r)) for r in rewards_list]))

    return summary
