#!/usr/bin/env python3
"""CLI and 1x parity verifier for inference-time per-arm adaptive clock evaluation."""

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
from bimanual.adaptive_clock import ClockConfig, VALID_MODES, rollout_adaptive_clock  # noqa: E402
from bimanual.eval_rollout_async import load_act_policy_from_ckpt, rollout_policy  # noqa: E402
from bimanual.metrics import summarize_trajectory_set  # noqa: E402


def _wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def _format_report(res: dict) -> str:
    qpos_trajs = res["qpos_trajs"]
    reward_trajs = res["reward_trajs"]
    success_steps = res["success_steps"]
    max_rewards = res["max_rewards"]
    n = len(reward_trajs)
    stats = summarize_trajectory_set(qpos_trajs, rewards_list=reward_trajs)
    succ_steps = [int(s) for s in success_steps if int(s) >= 0]
    all_steps = [int(len(r)) for r in reward_trajs]
    n_ge2 = int(np.sum(max_rewards >= 2))
    n_ge3 = int(np.sum(max_rewards >= 3))
    r_ge2_pct = (n_ge2 / n * 100.0) if n > 0 else 0.0
    p_4_given_3 = (len(succ_steps) / n_ge3 * 100.0) if n_ge3 > 0 else 0.0
    ci_lo, ci_hi = _wilson_ci95(len(succ_steps), n)

    mean_succ = float(np.mean(succ_steps)) if succ_steps else None
    mean_all = float(np.mean(all_steps)) if all_steps else 0.0
    succ_str = f"{mean_succ:.1f} steps ({mean_succ * DT:.2f}s)" if mean_succ is not None else "—"
    ps = res["proxy_stats"]
    gd = res["grip_diag"]

    lines = [
        f"=== Adaptive Clock Eval: {res['label']} | mode={res['config']['mode']} | N={n} | seed={res['seed']} ===",
        f"  Success (>=4)     : {len(succ_steps)}/{n} = {stats['success_rate_pct']:.1f}% (95% CI [{ci_lo:.1f}%, {ci_hi:.1f}%])",
        f"  Reward >=1 / >=2 / >=3 : {stats['reward_ge1_pct']:.1f}% / {r_ge2_pct:.1f}% / {stats['reward_ge3_pct']:.1f}%",
        f"  P(>=4 | >=3)      : {len(succ_steps)}/{n_ge3} = {p_4_given_3:.1f}%",
        f"  Mean return       : {stats['mean_return']:.1f}",
        f"  Avg success len   : {succ_str}",
        f"  Avg all-ep len    : {mean_all:.1f} steps ({mean_all * DT:.2f}s)",
        f"  Mean speed (L, R) : ({res['mean_sL']:.3f}, {res['mean_sR']:.3f}) | avg={res['mean_speed']:.3f}",
        f"  Sync lock / sw    : {res['sync_locked_frac']*100:.1f}% | {res['mean_sync_switches']:.2f} switches/ep | max|dTau|={res['max_phase_diff_mean']:.2f}",
        f"  Object drops (>=2-> <2): {res['obj_drops_total']}",
        f"  Proxy vs Oracle   : L(P={ps['prec_L']:.3f}, R={ps['rec_L']:.3f}, F1={ps['f1_L']:.3f}) | R(P={ps['prec_R']:.3f}, R={ps['rec_R']:.3f}, F1={ps['f1_R']:.3f}) | All F1={ps['f1_all']:.3f}",
        f"  Grip diag touch(n={gd['n_touch']}): g_obs={[round(x,3) for x in gd['touch_g_obs_q']]} | g_cmd={[round(x,3) for x in gd['touch_g_cmd_q']]} | res={[round(x,3) for x in gd['touch_g_res_q']]}",
        f"  Grip diag notouch(n={gd['n_notouch']}): g_obs={[round(x,3) for x in gd['notouch_g_obs_q']]} | g_cmd={[round(x,3) for x in gd['notouch_g_cmd_q']]} | res={[round(x,3) for x in gd['notouch_g_res_q']]}",
        f"  d_LR @ r==2 / r==3: r2={[round(x,3) for x in gd['d_LR_r2_q']]} | r3={[round(x,3) for x in gd['d_LR_r3_q']]}",
    ]
    return "\n".join(lines)


def _run_parity_check(args: argparse.Namespace) -> int:
    _, _, policy_cfg = load_act_policy_from_ckpt(args.ckpt_dir, ckpt_name=args.ckpt_name)
    num_queries = int(policy_cfg["num_queries"])
    all_ok = True
    modes = (False,) if args.parity_fast else (False, True)

    for t_agg in modes:
        tag = "temporal_agg=True" if t_agg else f"temporal_agg=False(H={num_queries})"
        ref = rollout_policy(
            ckpt_dir=args.ckpt_dir,
            ckpt_name=args.ckpt_name,
            task_name=args.task_name,
            high_gain=args.high_gain,
            num_rollouts=args.num_rollouts,
            max_timesteps=args.max_timesteps,
            temporal_agg=t_agg,
            temporal_agg_k=args.temporal_agg_k,
            seed=args.seed,
            label=f"ref_{tag}",
        )
        cfg = ClockConfig(
            mode="fixed_1x",
            temporal_agg=t_agg,
            temporal_agg_k=args.temporal_agg_k,
            re_query_period=num_queries,
        )
        cand = rollout_adaptive_clock(
            ckpt_dir=args.ckpt_dir,
            cfg=cfg,
            ckpt_name=args.ckpt_name,
            task_name=args.task_name,
            high_gain=args.high_gain,
            num_rollouts=args.num_rollouts,
            max_timesteps=args.max_timesteps,
            seed=args.seed,
            label=f"clock1x_{tag}",
        )

        max_init_diff = float(np.max(np.abs(ref["init_poses"] - cand["init_poses"])))
        max_qpos_diff = 0.0
        len_mismatch = 0
        for qa, qb in zip(ref["qpos_trajs"], cand["qpos_trajs"]):
            if qa.shape != qb.shape:
                len_mismatch += 1
            else:
                max_qpos_diff = max(max_qpos_diff, float(np.max(np.abs(qa - qb))))
        rew_match = bool(np.array_equal(ref["max_rewards"], cand["max_rewards"]))
        step_match = bool(np.array_equal(ref["success_steps"], cand["success_steps"]))
        ok = (max_init_diff == 0.0) and (len_mismatch == 0) and (max_qpos_diff <= 1e-6) and rew_match and step_match
        all_ok = all_ok and ok
        print(
            f"[PARITY {tag}] ok={ok} | init_diff={max_init_diff:.3e} | len_mismatch={len_mismatch} | "
            f"max_qpos_diff={max_qpos_diff:.3e} | rew_match={rew_match} | step_match={step_match}",
            flush=True,
        )

    return 0 if all_ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--ckpt_name", default="policy_last.ckpt")
    ap.add_argument("--task_name", default="sim_insertion_human")
    ap.add_argument("--mode", choices=VALID_MODES, default="fixed_1x")
    ap.add_argument("--num_rollouts", type=int, default=20)
    ap.add_argument("--max_timesteps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--high_gain", action="store_true", default=True)
    ap.add_argument("--normal_gain", action="store_true")
    ap.add_argument("--temporal_agg", action="store_true")
    ap.add_argument("--temporal_agg_k", type=float, default=0.01)
    ap.add_argument("--re_query_period", type=int, default=10)
    ap.add_argument("--s_min", type=float, default=1.0)
    ap.add_argument("--s_max", type=float, default=2.0)
    ap.add_argument("--s_sync", type=float, default=1.0)
    ap.add_argument("--global_speed", type=float, default=1.5)
    ap.add_argument("--max_phase_diff", type=float, default=12.0)
    ap.add_argument("--g_cmd_close", type=float, default=0.55)
    ap.add_argument("--g_hold_lo", type=float, default=0.06)
    ap.add_argument("--g_hold_hi", type=float, default=0.85)
    ap.add_argument("--g_res_min", type=float, default=0.04)
    ap.add_argument("--d_enter", type=float, default=0.22)
    ap.add_argument("--d_exit", type=float, default=0.27)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out_dir", default=str(ROOT / "data" / "outputs" / "bimanual" / "stage4_probe"))
    ap.add_argument("--verify_parity", action="store_true")
    ap.add_argument("--parity_fast", action="store_true")
    args = ap.parse_args()

    if args.normal_gain:
        args.high_gain = False

    if args.verify_parity:
        sys.exit(_run_parity_check(args))

    cfg = ClockConfig(
        mode=args.mode,
        s_min=args.s_min,
        s_max=args.s_max,
        s_sync=args.s_sync,
        global_speed=args.global_speed,
        temporal_agg=args.temporal_agg,
        temporal_agg_k=args.temporal_agg_k,
        re_query_period=args.re_query_period,
        max_phase_diff=args.max_phase_diff,
        g_cmd_close=args.g_cmd_close,
        g_hold_lo=args.g_hold_lo,
        g_hold_hi=args.g_hold_hi,
        g_res_min=args.g_res_min,
        d_enter=args.d_enter,
        d_exit=args.d_exit,
    )

    label = args.label or args.mode
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{label}_s{args.seed}_n{args.num_rollouts}.npz"

    res = rollout_adaptive_clock(
        ckpt_dir=args.ckpt_dir,
        cfg=cfg,
        ckpt_name=args.ckpt_name,
        task_name=args.task_name,
        high_gain=args.high_gain,
        num_rollouts=args.num_rollouts,
        max_timesteps=args.max_timesteps,
        seed=args.seed,
        label=label,
        out_npz=out_npz,
    )
    report = _format_report(res)
    print("\n" + report + "\n", flush=True)
    (out_dir / f"{label}_s{args.seed}_n{args.num_rollouts}.txt").write_text(report + "\n", encoding="utf-8")
    (out_dir / f"{label}_s{args.seed}_n{args.num_rollouts}_diag.json").write_text(
        json.dumps(
            {
                "config": res["config"],
                "mean_sL": res["mean_sL"],
                "mean_sR": res["mean_sR"],
                "mean_speed": res["mean_speed"],
                "sync_locked_frac": res["sync_locked_frac"],
                "mean_sync_switches": res["mean_sync_switches"],
                "max_phase_diff_mean": res["max_phase_diff_mean"],
                "obj_drops_total": res["obj_drops_total"],
                "proxy_counts": res["proxy_counts"],
                "proxy_stats": res["proxy_stats"],
                "grip_diag": res["grip_diag"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
