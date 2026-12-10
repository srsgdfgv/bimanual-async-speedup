#!/usr/bin/env python3
"""Stage 2 audit: verify per-arm entropy (H_L, H_R) alignment, idle-arm hijacking, and HDBSCAN sensitivity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import hdbscan
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "third_party", ROOT / "third_party" / "act"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bimanual.metrics import arm_motion_masks  # noqa: E402


def _zscore(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    s = float(np.std(arr))
    return (arr - float(np.mean(arr))) / (s if s > 1e-8 else 1.0)


def _long_idle_mask(active_mask: np.ndarray, min_run: int = 10) -> np.ndarray:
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


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.copy()
    pl = w // 2
    pr = w - 1 - pl
    return np.convolve(np.pad(x, (pl, pr), mode="edge"), np.ones(w, dtype=np.float64) / w, mode="valid")


def _select_pre_end(score: np.ndarray, orig_lbl: np.ndarray, t_end: int, init_c: int = 50) -> np.ndarray:
    lb = orig_lbl.copy()
    k_pre = int((orig_lbl[:t_end] == 0).sum())
    lb[:t_end] = 1
    k = min(k_pre, max(0, t_end - init_c))
    if k > 0:
        chosen = np.argsort(score[init_c:t_end], kind="stable")[:k]
        lb[init_c + chosen] = 0
    return lb


def _hdbscan_detailed(
    z_curve: np.ndarray,
    min_cluster_size: int = 5,
    neg_frac_thresh: float = 0.0,
    init_casual_frames: int = 50,
) -> dict:
    T = len(z_curve)
    X = np.stack((_zscore(np.arange(T, dtype=np.float64)), _zscore(z_curve)), axis=-1)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    clusterer.fit(X)
    raw_lbl = clusterer.labels_.copy()
    noise_frac = float((raw_lbl == -1).mean())
    n_clusters = int(len(np.unique(raw_lbl[raw_lbl >= 0])))

    init_lbl = raw_lbl.copy()
    init_lbl[:init_casual_frames] = -1
    refined = np.full_like(init_lbl, -1)
    dragged_pos, tot_prec = 0, 0
    for cid in np.unique(init_lbl[init_lbl >= 0]):
        mask = init_lbl == cid
        pts = X[mask]
        if float(np.mean(pts[:, 1] < 0)) > neg_frac_thresh:
            refined[mask] = 0
            tot_prec += int(mask.sum())
            dragged_pos += int((pts[:, 1] >= 0).sum())
    bin_lbl = np.abs(refined).astype(np.int64)
    return {
        "labels": bin_lbl,
        "noise_frac": noise_frac,
        "n_clusters": n_clusters,
        "prec_frac": float((bin_lbl == 0).mean()),
        "dragged_pos_frac": (dragged_pos / tot_prec) if tot_prec > 0 else 0.0,
        "switch_rate": float((bin_lbl[1:] != bin_lbl[:-1]).mean()) if T > 1 else 0.0,
    }


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = (a == 0), (b == 0)
    u = int((pa | pb).sum())
    return float((pa & pb).sum() / u) if u > 0 else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entropy_npz", default="data/outputs/bimanual/option1/per_arm_entropy_50ep.npz")
    ap.add_argument("--labels_npz", default="data/outputs/bimanual/option1/per_arm_labels_50ep.npz")
    ap.add_argument("--dataset_dir", default="data/sim_insertion_human")
    ap.add_argument("--compare_entropy_npz", default=None, help="Optional second proxy seed entropy npz for stability check.")
    args = ap.parse_args()

    ent = np.load(args.entropy_npz, allow_pickle=True)
    lbl = np.load(args.labels_npz, allow_pickle=True)
    episodes = list(ent["episodes"])
    dataset_dir = Path(args.dataset_dir)
    orig_list = [np.asarray(x, dtype=np.int64) for x in lbl["labels_orig"]]

    # 1. Cross-proxy seed stability (if provided)
    if args.compare_entropy_npz is not None:
        ent2 = np.load(args.compare_entropy_npz, allow_pickle=True)
        eps2 = list(ent2["episodes"])
        n_cmp = min(len(episodes), len(eps2))
        cL, cR, cG, ious_bm = [], [], [], []
        for i in range(n_cmp):
            e1, e2 = episodes[i], eps2[i]
            cL.append(float(np.corrcoef(e1["z_L"], e2["z_L"])[0, 1]))
            cR.append(float(np.corrcoef(e1["z_R"], e2["z_R"])[0, 1]))
            cG.append(float(np.corrcoef(e1["z_global"], e2["z_global"])[0, 1]))
            s1 = _smooth(np.minimum(e1["z_L"], e1["z_R"]), 11)
            s2 = _smooth(np.minimum(e2["z_L"], e2["z_R"]), 11)
            k = int((orig_list[i] == 0).sum())
            b1 = np.ones(len(s1), dtype=np.int64)
            b2 = np.ones(len(s2), dtype=np.int64)
            b1[50 + np.argsort(s1[50:], kind="stable")[:k]] = 0
            b2[50 + np.argsort(s2[50:], kind="stable")[:k]] = 0
            ious_bm.append(_iou(b1, b2))
        print(
            f"=== Cross-Proxy Seed Stability (N={n_cmp}) ===\n"
            f"  corr(z_L)={np.mean(cL):+.3f} | corr(z_R)={np.mean(cR):+.3f} | "
            f"corr(z_G)={np.mean(cG):+.3f} | budget_matched IoU={np.mean(ious_bm):.3f}\n",
            flush=True,
        )

    # 2. Regime alignment & strict pre-end control ablation
    masks_all = []
    for idx, ep in enumerate(episodes):
        T = int(ep["T"])
        with h5py.File(dataset_dir / f"episode_{idx}.hdf5", "r") as f:
            qpos = f["/observations/qpos"][()]
        m = arm_motion_masks(qpos)
        mL = np.concatenate([m["mL"], [False]])
        mR = np.concatenate([m["mR"], [False]])
        act_idx = np.flatnonzero(mL | mR)
        t_end = min(T, int(act_idx[-1]) + 15) if len(act_idx) else T
        tr = np.arange(T) >= t_end
        masks_all.append({"mL": mL, "mR": mR, "t_end": t_end, "tr": tr})

    print(f"=== Strict Equal-PreEndLen Control Ablation (N={len(episodes)}) ===", flush=True)
    schemes: dict[str, list[np.ndarray]] = {
        "labels_orig (14D HDBSCAN)": orig_list,
        "naive_min (min zL,zR)": [],
        "motion_only (NO entropy)": [],
        "global_idle_gated (14D, run>=10)": [],
        "perarm_active_gated (7D, run>=10)": [],
    }
    for idx, (ep, mk) in enumerate(zip(episodes, masks_all)):
        T, t_end = int(ep["T"]), mk["t_end"]
        mL, mR = mk["mL"], mk["mR"]
        zL = np.asarray(ep["z_L"], dtype=np.float64)
        zR = np.asarray(ep["z_R"], dtype=np.float64)
        zG = np.asarray(ep["z_global"], dtype=np.float64)
        lo = orig_list[idx]

        actL = ~_long_idle_mask(mL, min_run=10)
        actR = ~_long_idle_mask(mR, min_run=10)
        sg = zG.copy()
        sg[(~actL) & (~actR)] = 3.0
        sp = np.full(T, 3.0, dtype=np.float64)
        sp[actL & actR] = np.minimum(zL[actL & actR], zR[actL & actR])
        sp[actL & (~actR)] = zL[actL & (~actR)]
        sp[(~actL) & actR] = zR[(~actL) & actR]

        schemes["naive_min (min zL,zR)"].append(_select_pre_end(_smooth(np.minimum(zL, zR), 11), lo, t_end))
        schemes["motion_only (NO entropy)"].append(_select_pre_end(_smooth(np.where(mL | mR, 0.0, 3.0), 11), lo, t_end))
        schemes["global_idle_gated (14D, run>=10)"].append(_select_pre_end(_smooth(np.clip(sg, -5.0, 3.0), 11), lo, t_end))
        schemes["perarm_active_gated (7D, run>=10)"].append(_select_pre_end(_smooth(np.clip(sp, -5.0, 3.0), 11), lo, t_end))

    for name, seqs in schemes.items():
        l_g, r_g, ins, bm, pre_idl, pre_len, sw = [], [], [], [], [], [], []
        for lb, ep, mk in zip(seqs, episodes, masks_all):
            T, t_end = len(lb), mk["t_end"]
            p = lb == 0
            cL, cR = ep.get("L_close"), ep.get("R_close")
            if cL is not None:
                l_g.append(p[max(0, int(cL) - 30) : min(T, int(cL) + 15)].mean() * 100)
            if cR is not None:
                r_g.append(p[max(0, int(cR) - 30) : min(T, int(cR) + 15)].mean() * 100)
            if cL is not None and cR is not None and t_end > max(int(cL), int(cR)):
                ins.append(p[max(int(cL), int(cR)) : t_end].mean() * 100)
            bm.append(p[mk["mL"] & mk["mR"] & (~mk["tr"])].mean() * 100)
            pre_idl.append(p[(~mk["mL"]) & (~mk["mR"]) & (~mk["tr"])].mean() * 100)
            pre_len.append(float((lb[:t_end] == 0).sum() / 2.0 + (lb[:t_end] == 1).sum() / 4.0))
            sw.append((lb[1:t_end] != lb[: t_end - 1]).mean())
        print(
            f"  {name:34s} | PreEndLen={np.mean(pre_len):5.1f} | L_g={np.mean(l_g):5.1f}% | "
            f"R_g={np.mean(r_g):5.1f}% | Ins={np.mean(ins):5.1f}% | BothM={np.mean(bm):5.1f}% | "
            f"PreIdle={np.mean(pre_idl):5.1f}% | Sw={np.mean(sw):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
