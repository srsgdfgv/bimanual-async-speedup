#!/usr/bin/env python3
"""Unified Stage-1 evaluator for ACT / DemoSpeedup checkpoints (defaults to policy_last.ckpt)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "third_party", ROOT / "third_party" / "act"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from act.constants import DT  # noqa: E402
from bimanual.eval_rollout_async import rollout_policy  # noqa: E402
from bimanual.metrics import summarize_trajectory_set  # noqa: E402

DEFAULT_CONFIG_PATH = ROOT / "configs" / "bimanual_eval_config.json"


def _fmt(v: float | int | None, fmt: str = ".1f", suf: str = "") -> str:
    return "—" if v is None else f"{v:{fmt}}{suf}"


def _wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def _format_summary(
    tag: str,
    ckpt_name: str,
    task_name: str,
    high_gain: bool,
    seed: int,
    qpos_trajs: list[np.ndarray],
    reward_trajs: list[np.ndarray],
    success_steps: np.ndarray,
) -> str:
    n = len(reward_trajs)
    stats = summarize_trajectory_set(qpos_trajs, rewards_list=reward_trajs)
    succ_steps = [int(s) for s in success_steps if int(s) >= 0]
    all_steps = [int(len(r)) for r in reward_trajs]
    mean_succ_len = float(np.mean(succ_steps)) if succ_steps else None
    mean_succ_sec = (mean_succ_len * DT) if mean_succ_len is not None else None
    mean_all_len = float(np.mean(all_steps)) if all_steps else None
    mean_all_sec = (mean_all_len * DT) if mean_all_len is not None else None
    ci_lo, ci_hi = _wilson_ci95(len(succ_steps), n)

    lines = [
        f"=== Eval Summary: {tag} / {ckpt_name} (task={task_name}, high_gain={high_gain}, seed={seed}, N={n}) ===",
        f"  Success (>=4)     : {len(succ_steps)}/{n} = {stats['success_rate_pct']:.1f}% (95% Wilson CI: [{ci_lo:.1f}%, {ci_hi:.1f}%])",
        f"  Reward >= 3       : {stats['reward_ge3_pct']:.1f}%",
        f"  Reward >= 1       : {stats['reward_ge1_pct']:.1f}%",
        f"  Mean return       : {stats['mean_return']:.1f}",
        f"  Avg success len   : {_fmt(mean_succ_len, '.1f', ' steps')} ({_fmt(mean_succ_sec, '.2f', 's')})",
        f"  Avg all-ep len    : {_fmt(mean_all_len, '.1f', ' steps')} ({_fmt(mean_all_sec, '.2f', 's')})",
        f"  Single-arm share  : {stats['single_arm_active_pct']:.1f}% | Both: {stats['both_pct']:.1f}%",
        f"  |R_close-L_close| : {_fmt(stats['grasp_gap_sec_mean'], '.2f', 's')}",
        f"  std(L / R)        : {_fmt(stats['L_close_std'])} / {_fmt(stats['R_close_std'])} frames",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--eval_config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--ckpt_names", nargs="+", default=None)
    ap.add_argument("--task_name", default=None)
    ap.add_argument("--num_rollouts", type=int, default=None)
    ap.add_argument("--max_timesteps", type=int, default=None)
    ap.add_argument("--high_gain", action="store_true", default=None)
    ap.add_argument("--normal_gain", action="store_true")
    ap.add_argument("--no_temporal_agg", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out_dir", default=None, help="Optional directory to write eval outputs instead of ckpt_dir.")
    args = ap.parse_args()

    cfg: dict = {}
    cfg_path = Path(args.eval_config)
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    ckpt_names = args.ckpt_names or [cfg.get("ckpt_name", "policy_last.ckpt")]
    task_name = args.task_name or cfg.get("task_name", "sim_insertion_human")
    num_rollouts = int(args.num_rollouts if args.num_rollouts is not None else cfg.get("num_rollouts", 100))
    seed = int(args.seed if args.seed is not None else cfg.get("eval_seed", 1000))
    if args.normal_gain:
        high_gain = False
    elif args.high_gain is not None:
        high_gain = True
    else:
        high_gain = bool(cfg.get("high_gain", True))
    temporal_agg = False if args.no_temporal_agg else bool(cfg.get("temporal_agg", True))
    temporal_agg_k = float(cfg.get("temporal_agg_k", 0.01))
    task_defaults = cfg.get("task_defaults", {}).get(task_name, {})
    max_timesteps = (
        int(args.max_timesteps)
        if args.max_timesteps is not None
        else task_defaults.get("max_timesteps", cfg.get("max_timesteps"))
    )

    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.label or ckpt_dir.name

    for ckpt_name in ckpt_names:
        ckpt_path = ckpt_dir / ckpt_name
        if not ckpt_path.exists():
            print(f"[skip] missing {ckpt_path}", flush=True)
            continue

        stem = Path(ckpt_name).stem
        suffix = f"_s{seed}_n{num_rollouts}" if (seed != 1000 or num_rollouts != 50) else ""
        out_npz = out_dir / f"eval_bimanual_{stem}{suffix}.npz"
        res = rollout_policy(
            ckpt_dir,
            ckpt_name=ckpt_name,
            task_name=task_name,
            high_gain=high_gain,
            num_rollouts=num_rollouts,
            max_timesteps=max_timesteps,
            temporal_agg=temporal_agg,
            temporal_agg_k=temporal_agg_k,
            seed=seed,
            label=f"{tag}:{stem}",
            out_npz=out_npz,
        )

        summary_txt = _format_summary(
            tag,
            ckpt_name,
            task_name,
            high_gain,
            seed,
            res["qpos_trajs"],
            res["reward_trajs"],
            res["success_steps"],
        )
        if num_rollouts > 50:
            sub_txt = _format_summary(
                f"{tag}[first50]",
                ckpt_name,
                task_name,
                high_gain,
                seed,
                res["qpos_trajs"][:50],
                res["reward_trajs"][:50],
                res["success_steps"][:50],
            )
            summary_txt = summary_txt + "\n\n" + sub_txt

        print("\n" + summary_txt + "\n", flush=True)
        (out_dir / f"eval_bimanual_{stem}{suffix}.txt").write_text(summary_txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
