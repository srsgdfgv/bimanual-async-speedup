#!/usr/bin/env python3
"""Verification 2: Asynchronous parallel re-scheduling + MuJoCo physics replay verification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "third_party", ROOT / "third_party" / "act"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bimanual.metrics import detect_grasp_frames, summarize_trajectory_set  # noqa: E402
from bimanual.parallel_reschedule import (  # noqa: E402
    build_parallel_schedule,
    load_or_recover_init_poses,
    make_insertion_physics,
    refine_init_poses_on_original,
    run_physics_replay,
)
from tsr.embodiment.fk_keypoints import AlohaScene  # noqa: E402
from tsr.perception.object_pipeline import ObjectTracker  # noqa: E402


def _save_aloha_hdf5(path: Path, action: np.ndarray, replay: dict) -> None:
    """Save a physics-verified replay trajectory in standard ALOHA HDF5 format."""
    with h5py.File(path, "w") as out_f:
        out_f.attrs["sim"] = True
        out_f.create_dataset("action", data=action, compression="gzip")
        obs = out_f.create_group("observations")
        obs.create_dataset("qpos", data=replay["qpos"], compression="gzip")
        obs.create_dataset("qvel", data=replay["qvel"], compression="gzip")
        imgs = obs.create_group("images")
        imgs.create_dataset("top", data=replay["images_top"], compression="gzip")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_cfg", default=str(ROOT / "configs/tasks/sim_insertion_human.yaml"))
    ap.add_argument("--dataset_dir", default=str(ROOT / "data/sim_insertion_human"))
    ap.add_argument("--max_episodes", type=int, default=10)
    ap.add_argument("--approach_stride", type=int, default=1, help="1=pure parallel (1x single-arm); 2=parallel+2x approach")
    ap.add_argument("--post_grasp_margin", type=int, default=20)
    ap.add_argument("--min_idle_run", type=int, default=10)
    ap.add_argument("--high_gain", action="store_true")
    ap.add_argument("--refine_init", action="store_true", help="Calibrate 1-3mm XY init_pose residual on original demo only")
    ap.add_argument("--export_hdf5", default=None, help="Optional dir to save verified reward==4 parallel HDF5 episodes")
    ap.add_argument("--export_orig_matched", default=None, help="Optional dir to also save matched original reward==4 HDF5 episodes")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.task_cfg))
    dataset_dir = Path(args.dataset_dir)
    init_cache = ROOT / "data/outputs/bimanual/init_poses_v2"

    scene = AlohaScene(str(ROOT / cfg["xml"]))
    tracker = ObjectTracker(scene, cfg["objects"], cfg["camera"], cfg["track"])
    physics, task, n_sub = make_insertion_physics(high_gain=args.high_gain)

    export_dir = Path(args.export_hdf5) if args.export_hdf5 else None
    export_orig_dir = Path(args.export_orig_matched) if args.export_orig_matched else None
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
    if export_orig_dir is not None:
        if export_dir is None:
            raise ValueError("--export_orig_matched requires --export_hdf5")
        export_orig_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[v2_parallel_replay] episodes={args.max_episodes} | approach_stride={args.approach_stride} | "
        f"post_grasp_margin={args.post_grasp_margin} | high_gain={args.high_gain} | refine_init={args.refine_init}",
        flush=True,
    )

    orig_qpos_list, par_qpos_list = [], []
    orig_rews, par_rews = [], []
    ep_pairs: list[tuple[int, int, int]] = []
    exported = 0

    for ep in range(args.max_episodes):
        ep_path = dataset_dir / f"episode_{ep}.hdf5"
        with h5py.File(ep_path, "r") as f:
            qpos = f["observations/qpos"][()]
            action = f["action"][()]

        peg0, sock0, is_ref = load_or_recover_init_poses(
            ep,
            dataset_dir=dataset_dir,
            init_cache_dir=init_cache,
            tracker=tracker,
            scene=scene,
        )

        ref_tag = ""
        if args.refine_init and not is_ref:
            peg0, sock0, _, changed = refine_init_poses_on_original(
                physics, task, n_sub, peg0, sock0, action
            )
            np.savez_compressed(
                init_cache / f"episode_{ep}.npz",
                peg=peg0,
                socket=sock0,
                version=np.int32(2),
                refined=np.bool_(True),
            )
            if changed:
                ref_tag = " [refined]"

        orig_rep = run_physics_replay(physics, task, n_sub, peg0, sock0, action, render_top=False)
        sched = build_parallel_schedule(
            qpos,
            action,
            approach_stride=args.approach_stride,
            post_grasp_margin=args.post_grasp_margin,
            min_idle_run=args.min_idle_run,
        )
        if not sched["valid"]:
            print(f"  ep{ep:02d}: SKIP ({sched['reason']})", flush=True)
            continue

        need_render = export_dir is not None
        par_rep = run_physics_replay(
            physics,
            task,
            n_sub,
            peg0,
            sock0,
            sched["action"],
            render_top=need_render,
        )

        orig_qpos_list.append(orig_rep["qpos"])
        par_qpos_list.append(par_rep["qpos"])
        orig_rews.append(orig_rep["rewards"])
        par_rews.append(par_rep["rewards"])
        ep_pairs.append((ep, orig_rep["max_reward"], par_rep["max_reward"]))

        cL_p, cR_p = detect_grasp_frames(par_rep["qpos"])
        gap_o = abs(sched["cR_orig"] - sched["cL_orig"])
        gap_p = abs(cR_p - cL_p) if (cL_p is not None and cR_p is not None) else -1

        saved_tag = ""
        should_save = (
            export_dir is not None
            and par_rep["max_reward"] >= 4
            and (export_orig_dir is None or orig_rep["max_reward"] >= 4)
        )
        if should_save:
            _save_aloha_hdf5(export_dir / f"episode_{exported}.hdf5", sched["action"], par_rep)
            if export_orig_dir is not None:
                orig_rendered = run_physics_replay(physics, task, n_sub, peg0, sock0, action, render_top=True)
                _save_aloha_hdf5(export_orig_dir / f"episode_{exported}.hdf5", action, orig_rendered)
            exported += 1
            saved_tag = f" -> saved ep{exported - 1}"

        print(
            f"  ep{ep:02d}: T {sched['T_orig']}->{sched['T_new']} ({sched['T_orig']/sched['T_new']:.2f}x) | "
            f"orig_r={orig_rep['max_reward']} par_r={par_rep['max_reward']} | "
            f"|R-L| {gap_o:3d}->{gap_p:3d} frames{ref_tag}{saved_tag}",
            flush=True,
        )

    s_orig = summarize_trajectory_set(orig_qpos_list, rewards_list=orig_rews)
    s_par = summarize_trajectory_set(par_qpos_list, rewards_list=par_rews)

    def _fmt(v, fmt=".1f", suf=""):
        return "—" if v is None else f"{v:{fmt}}{suf}"

    print("\n=== Summary (Original Replay vs Async Parallel Replay) ===", flush=True)
    for tag, s in (("Original", s_orig), ("Parallel", s_par)):
        print(
            f"  {tag:8s} : succ={_fmt(s.get('success_rate_pct'), '.0f', '%')} | len={s['mean_len']:.1f} | "
            f"single_arm={s['single_arm_active_pct']:.1f}% | both={s['both_pct']:.1f}% | "
            f"|R-L|={_fmt(s['grasp_gap_sec_mean'], '.2f', 's')} | "
            f"std(L/R)=({_fmt(s['L_close_std'])}/{_fmt(s['R_close_std'])})",
            flush=True,
        )

    both_ok = [ep for ep, ro, rp in ep_pairs if ro >= 4 and rp >= 4]
    broken = [ep for ep, ro, rp in ep_pairs if ro >= 4 and rp < 4]
    recovered = [ep for ep, ro, rp in ep_pairs if ro < 4 and rp >= 4]
    both_bad = [ep for ep, ro, rp in ep_pairs if ro < 4 and rp < 4]
    n_orig_ok = len(both_ok) + len(broken)
    pres_rate = (len(both_ok) / n_orig_ok * 100.0) if n_orig_ok > 0 else 0.0

    print("\n=== 2x2 Breakdown (Preservation Rate) ===", flush=True)
    print(f"  Orig==4 & Par==4 (preserved) : {len(both_ok)}", flush=True)
    print(f"  Orig==4 & Par<4  (broken)    : {len(broken)} {broken if broken else ''}", flush=True)
    print(f"  Orig<4  & Par==4 (recovered) : {len(recovered)} {recovered if recovered else ''}", flush=True)
    print(f"  Orig<4  & Par<4  (orig fail) : {len(both_bad)} {both_bad if both_bad else ''}", flush=True)
    print(f"  P(Par==4 | Orig==4)          : {len(both_ok)}/{n_orig_ok} = {pres_rate:.1f}%", flush=True)

    if export_dir is not None:
        if export_orig_dir is not None:
            print(f"  Exported {exported}/{len(par_rews)} matched (Orig==4 & Par==4) pairs to {export_dir} and {export_orig_dir}", flush=True)
        else:
            print(f"  Exported {exported}/{len(par_rews)} verified reward>=4 episodes to {export_dir}", flush=True)


if __name__ == "__main__":
    main()
