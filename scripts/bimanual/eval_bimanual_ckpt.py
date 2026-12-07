#!/usr/bin/env python3
"""Fast live-progress evaluator for ACT checkpoints (supports both best and last ckpts)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "third_party", ROOT / "third_party" / "act"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from act.constants import DT  # noqa: E402
from bimanual.eval_rollout_async import rollout_insertion_policy  # noqa: E402
from bimanual.metrics import summarize_trajectory_set  # noqa: E402


def _fmt(v: float | int | None, fmt: str = ".1f", suf: str = "") -> str:
    return "—" if v is None else f"{v:{fmt}}{suf}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--ckpt_names", nargs="+", default=["policy_best.ckpt", "policy_last.ckpt"])
    ap.add_argument("--num_rollouts", type=int, default=50)
    ap.add_argument("--high_gain", action="store_true")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    tag = args.label or ckpt_dir.name

    for ckpt_name in args.ckpt_names:
        ckpt_path = ckpt_dir / ckpt_name
        if not ckpt_path.exists():
            print(f"[skip] missing {ckpt_path}", flush=True)
            continue

        stem = Path(ckpt_name).stem
        out_npz = ckpt_dir / f"eval_bimanual_{stem}.npz"
        res = rollout_insertion_policy(
            ckpt_dir,
            ckpt_name=ckpt_name,
            high_gain=args.high_gain,
            num_rollouts=args.num_rollouts,
            seed=args.seed,
            label=f"{tag}:{stem}",
            out_npz=out_npz,
        )

        stats = summarize_trajectory_set(res["qpos_trajs"], rewards_list=res["reward_trajs"])
        succ_steps = [int(s) for s in res["success_steps"] if int(s) >= 0]
        mean_succ_len = float(np.mean(succ_steps)) if succ_steps else None
        mean_succ_sec = (mean_succ_len * DT) if mean_succ_len is not None else None

        lines = [
            f"=== Eval Summary: {tag} / {ckpt_name} (high_gain={args.high_gain}, N={args.num_rollouts}) ===",
            f"  Success (>=4)     : {len(succ_steps)}/{args.num_rollouts} = {stats['success_rate_pct']:.1f}%",
            f"  Reward >= 3       : {stats['reward_ge3_pct']:.1f}%",
            f"  Reward >= 1       : {stats['reward_ge1_pct']:.1f}%",
            f"  Mean return       : {stats['mean_return']:.1f}",
            f"  Avg success len   : {_fmt(mean_succ_len, '.1f', ' steps')} ({_fmt(mean_succ_sec, '.2f', 's')})",
            f"  Single-arm share  : {stats['single_arm_active_pct']:.1f}% | Both: {stats['both_pct']:.1f}%",
            f"  |R_close-L_close| : {_fmt(stats['grasp_gap_sec_mean'], '.2f', 's')}",
            f"  std(L / R)        : {_fmt(stats['L_close_std'])} / {_fmt(stats['R_close_std'])} frames",
        ]
        summary_txt = "\n".join(lines)
        print("\n" + summary_txt + "\n", flush=True)
        (ckpt_dir / f"eval_bimanual_{stem}.txt").write_text(summary_txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
