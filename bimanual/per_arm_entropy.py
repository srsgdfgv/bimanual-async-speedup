"""Decompose DemoSpeedup's 14-DoF proxy ACT action entropy into global vs per-arm (H_L, H_R)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch

from act.act_utils import set_seed
from act.detr.models.entropy_utils import KDE
from bimanual.eval_rollout_async import load_act_policy_from_ckpt
from bimanual.metrics import arm_motion_masks, detect_grasp_frames


def _zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-8 else 1.0)


def compute_per_arm_entropy(
    ckpt_dir: str | Path,
    dataset_dir: str | Path,
    num_episodes: int = 10,
    ckpt_name: str = "policy_last.ckpt",
    out_npz: str | Path | None = None,
) -> dict:
    """Compute H_global (14D), H_L (7D), H_R (7D) on `num_episodes` demos using DemoSpeedup's KDE."""
    set_seed(2)
    policy, stats, policy_cfg = load_act_policy_from_ckpt(ckpt_dir, ckpt_name=ckpt_name)
    num_queries = int(policy_cfg["num_queries"])
    kde = KDE()

    qpos_mean = stats["qpos_mean"]
    qpos_std = stats["qpos_std"]

    dataset_dir = Path(dataset_dir)
    episodes_out: list[dict] = []

    print(
        f"[per_arm_entropy] ckpt={Path(ckpt_dir) / ckpt_name} | num_queries={num_queries} | "
        f"episodes={num_episodes}",
        flush=True,
    )

    corrs, asym_fracs, dil_L_list, dil_R_list, drag_list = [], [], [], [], []

    for ep in range(num_episodes):
        ep_path = dataset_dir / f"episode_{ep}.hdf5"
        with h5py.File(ep_path, "r") as root:
            all_qpos = root["/observations/qpos"][()]
            all_imgs = root["/observations/images/top"][()]
            labels = root["/labels"][()] if "labels" in root else None

        T = len(all_qpos)
        # Buffer for overlapping chunk samples at each timestep (matches label_entropy)
        all_time_samples = torch.zeros([T, T + num_queries, 10, 14], device="cuda")

        H_g = np.zeros(T, dtype=np.float32)
        H_l = np.zeros(T, dtype=np.float32)
        H_r = np.zeros(T, dtype=np.float32)

        with torch.inference_mode():
            for t in range(T):
                qpos_t = torch.from_numpy((all_qpos[t] - qpos_mean) / qpos_std).float().cuda().unsqueeze(0)
                img_t = (
                    torch.from_numpy(all_imgs[t] / 255.0)
                    .float()
                    .cuda()
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .permute(0, 1, 4, 2, 3)
                )
                # get_samples returns (num_samples, 1, num_queries, 14) -> normalize to (num_queries, num_samples, 14)
                action_samples = policy.get_samples(qpos_t, img_t).squeeze()
                if action_samples.ndim == 3 and action_samples.shape[0] != num_queries and action_samples.shape[1] == num_queries:
                    action_samples = action_samples.permute(1, 0, 2)
                assert action_samples.shape == (num_queries, 10, 14), f"Unexpected samples shape: {action_samples.shape}"
                all_time_samples[t, t : t + num_queries] = action_samples

                s0 = max(0, t - num_queries + 1)
                cur_samples = all_time_samples[s0 : t + 1, t].reshape(1, -1, 14)
                H_g[t] = float(kde.kde_entropy(cur_samples).item())
                H_l[t] = float(kde.kde_entropy(cur_samples[:, :, :7]).item())
                H_r[t] = float(kde.kde_entropy(cur_samples[:, :, 7:14]).item())

        z_g = _zscore(H_g)
        z_l = _zscore(H_l)
        z_r = _zscore(H_r)

        prec_g = z_g < 0.0
        prec_l = z_l < 0.0
        prec_r = z_r < 0.0

        corr = float(np.corrcoef(z_l, z_r)[0, 1])
        asym_frac = float((prec_l != prec_r).mean())
        corrs.append(corr)
        asym_fracs.append(asym_frac)

        cL, cR = detect_grasp_frames(all_qpos)
        dil_L = None
        dil_R = None
        if cL is not None:
            w = slice(max(0, cL - 30), min(T, cL + 15))
            # Active arm is low-entropy (z_l < 0), yet global label is casual (z_g >= 0 or /labels==1)
            need_l = prec_l[w]
            if need_l.sum() > 0:
                if labels is not None:
                    dil_L = float((need_l & (labels[w] == 1)).sum() / need_l.sum())
                else:
                    dil_L = float((need_l & (~prec_g[w])).sum() / need_l.sum())
                dil_L_list.append(dil_L)
        if cR is not None:
            w = slice(max(0, cR - 30), min(T, cR + 15))
            need_r = prec_r[w]
            if need_r.sum() > 0:
                if labels is not None:
                    dil_R = float((need_r & (labels[w] == 1)).sum() / need_r.sum())
                else:
                    dil_R = float((need_r & (~prec_g[w])).sum() / need_r.sum())
                dil_R_list.append(dil_R)

        # Conservative drag: global precision frames where one arm is high-entropy (casual) or idle
        motion = arm_motion_masks(all_qpos)
        xor_arm = np.concatenate([motion["mL"] ^ motion["mR"], [False]])
        prec_ref = (labels == 0) if labels is not None else prec_g
        drag = float((prec_ref & xor_arm).sum() / max(int(prec_ref.sum()), 1))
        drag_list.append(drag)

        episodes_out.append(
            {
                "episode": ep,
                "T": T,
                "H_global": H_g,
                "H_L": H_l,
                "H_R": H_r,
                "z_global": z_g,
                "z_L": z_l,
                "z_R": z_r,
                "labels": labels,
                "vL": motion["vL"],
                "vR": motion["vR"],
                "L_close": cL,
                "R_close": cR,
                "corr_LR": corr,
                "asym_frac": asym_frac,
                "dil_L": dil_L,
                "dil_R": dil_R,
                "drag_only1": drag,
            }
        )

        print(
            f"  [entropy] ep{ep:02d} T={T} | corr(zL,zR)={corr:+.2f} | asym={asym_frac*100:4.1f}% | "
            f"dil_L={f'{dil_L*100:.0f}%' if dil_L is not None else '--':>4s} "
            f"dil_R={f'{dil_R*100:.0f}%' if dil_R is not None else '--':>4s} | "
            f"prec_single_arm_drag={drag*100:4.1f}%",
            flush=True,
        )

    summary = {
        "num_episodes": num_episodes,
        "corr_LR_mean": float(np.mean(corrs)),
        "asym_frac_mean_pct": float(np.mean(asym_fracs) * 100.0),
        "dil_L_mean_pct": float(np.mean(dil_L_list) * 100.0) if dil_L_list else None,
        "dil_R_mean_pct": float(np.mean(dil_R_list) * 100.0) if dil_R_list else None,
        "drag_only1_mean_pct": float(np.mean(drag_list) * 100.0),
    }

    if out_npz is not None:
        out_path = Path(out_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            episodes=np.array(episodes_out, dtype=object),
            summary=np.array(summary, dtype=object),
        )

    del policy
    torch.cuda.empty_cache()
    return {"episodes": episodes_out, "summary": summary}
