"""Causal barrier detection, contiguous per-arm parallel re-scheduling, and MuJoCo replay verification."""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
from dm_control import mujoco

from act.constants import DT, XML_DIR
from act.sim_env import BOX_POSE, InsertionTask
from bimanual.metrics import arm_motion_masks, detect_grasp_frames, first_active_frame
from tsr.embodiment.fk_keypoints import AlohaScene
from tsr.perception.object_pipeline import ObjectTracker, color_mask


def _init_pose_axis_aligned(
    tracker: ObjectTracker,
    name: str,
    obs: np.ndarray,
    z0: float = 0.05,
) -> np.ndarray:
    """Recover initial object pose with fixed tabletop z and axis-aligned identity quaternion."""
    ys, xs = np.nonzero(obs)
    xy = tracker._backproject(np.array([xs.mean(), ys.mean()]), z0)[:2]
    pose = np.array([xy[0], xy[1], z0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    refined, _ = tracker.refine(name, pose, obs, dims=(0, 1))
    refined[2] = z0
    refined[3:] = [1.0, 0.0, 0.0, 0.0]
    return refined


def load_or_recover_init_poses(
    episode_idx: int,
    dataset_dir: Path,
    init_cache_dir: Path | None = None,
    tracker: ObjectTracker | None = None,
    scene: AlohaScene | None = None,
    require_refined: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return initial (t=0) axis-aligned poses (peg, socket, is_refined) from v2 cache or vision."""
    if init_cache_dir is not None:
        c_path = init_cache_dir / f"episode_{episode_idx}.npz"
        if c_path.exists():
            with np.load(c_path) as z:
                ver = int(z["version"]) if "version" in z else 1
                is_ref = bool(z["refined"]) if "refined" in z else False
                if ver >= 2 and (not require_refined or is_ref):
                    return z["peg"].copy(), z["socket"].copy(), is_ref

    if tracker is None or scene is None:
        raise RuntimeError(f"Episode {episode_idx} not in v2 cache and no ObjectTracker provided.")

    with h5py.File(dataset_dir / f"episode_{episode_idx}.hdf5", "r") as f:
        qpos0 = f["observations/qpos"][0]
        img0 = f["observations/images/top"][0]

    scene.set_robot(qpos0)
    peg0 = _init_pose_axis_aligned(tracker, "peg", color_mask(img0, "red"))
    sock0 = _init_pose_axis_aligned(tracker, "socket", color_mask(img0, "blue"))

    if init_cache_dir is not None:
        init_cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            init_cache_dir / f"episode_{episode_idx}.npz",
            peg=peg0,
            socket=sock0,
            version=np.int32(2),
            refined=np.bool_(False),
        )
    return peg0, sock0, False


def refine_init_poses_on_original(
    physics: mujoco.Physics,
    task: InsertionTask,
    n_sub: int,
    peg0: np.ndarray,
    sock0: np.ndarray,
    orig_action: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Calibrate 1-3mm XY visual residual using ONLY the original demo action sequence."""
    rep0 = run_physics_replay(physics, task, n_sub, peg0, sock0, orig_action, render_top=False)
    if rep0["max_reward"] >= 4:
        return peg0, sock0, rep0["max_reward"], False

    best_peg, best_sock = peg0.copy(), sock0.copy()
    best_r = rep0["max_reward"]

    # 2-stage coordinate search over (peg_x, peg_y, sock_x, sock_y)
    for step in (0.003, 0.0015):
        for obj_idx, coord in ((0, 0), (0, 1), (1, 0), (1, 1)):
            for sign in (1.0, -1.0):
                cand_p = best_peg.copy()
                cand_s = best_sock.copy()
                if obj_idx == 0:
                    cand_p[coord] += sign * step
                else:
                    cand_s[coord] += sign * step
                r = run_physics_replay(physics, task, n_sub, cand_p, cand_s, orig_action, render_top=False)[
                    "max_reward"
                ]
                if r > best_r:
                    best_peg, best_sock, best_r = cand_p, cand_s, r
                if best_r >= 4:
                    return best_peg, best_sock, best_r, True
    return best_peg, best_sock, best_r, (best_r > rep0["max_reward"])


def _excise_arm_truly_idle(
    act_arm: np.ndarray,
    active_mask: np.ndarray,
    grasp_frame: int,
    t_sync: int,
    approach_stride: int = 1,
    min_idle_run: int = 10,
    max_drift_empty: float = 0.02,
    max_drift_carry: float = 0.005,
    max_grip_drift: float = 0.01,
    max_step: float = 0.012,
    grasp_pad_pre: int = 30,
    grasp_pad_post: int = 20,
    trail_settle: int = 10,
) -> np.ndarray:
    """Excise drift-bounded static idle runs >= min_idle_run and smoothly bridge endpoints."""
    g_lo = max(0, grasp_frame - grasp_pad_pre)
    g_hi = min(t_sync, grasp_frame + grasp_pad_post)
    out_acts: list[np.ndarray] = []
    pre_act_count = 0
    t = 0
    while t < t_sync:
        if (g_lo <= t < g_hi) or active_mask[t]:
            if t < g_lo and approach_stride > 1:
                if pre_act_count % approach_stride == 0:
                    out_acts.append(act_arm[t])
                pre_act_count += 1
            else:
                out_acts.append(act_arm[t])
            t += 1
            continue

        drift_lim = max_drift_carry if t >= grasp_frame else max_drift_empty
        j = t
        while j < t_sync and (not active_mask[j]) and not (g_lo <= j < g_hi):
            if (
                np.linalg.norm(act_arm[j, :6] - act_arm[t, :6]) > drift_lim
                or abs(float(act_arm[j, 6] - act_arm[t, 6])) > max_grip_drift
            ):
                break
            j += 1

        run_len = j - t
        if run_len >= min_idle_run:
            if t == 0:
                out_acts.append(act_arm[j - 1])
            else:
                k_keep = min(trail_settle, run_len) if j == t_sync else 1
                for u in range(t, t + k_keep):
                    out_acts.append(act_arm[u])
                start_pt = act_arm[t + k_keep - 1]
                end_pt = act_arm[j - 1]
                dist = float(np.linalg.norm(end_pt[:6] - start_pt[:6]))
                nb = max(1, int(np.ceil(dist / max_step)))
                for s in range(1, nb + 1):
                    al = s / nb
                    out_acts.append((1.0 - al) * start_pt + al * end_pt)
        else:
            for u in range(t, j):
                out_acts.append(act_arm[u])
        t = j

    if not out_acts:
        out_acts.append(act_arm[max(0, t_sync - 1)])
    return np.asarray(out_acts, dtype=np.float32)


def build_parallel_schedule(
    qpos: np.ndarray,
    action: np.ndarray,
    approach_stride: int = 1,
    post_grasp_margin: int = 20,
    min_idle_run: int = 10,
    v_thresh: float = 0.004,
    g_thresh: float = 0.005,
) -> dict:
    """Build per-arm asynchronous parallel resampled actions with causal barrier alignment."""
    T = len(qpos)
    cL, cR = detect_grasp_frames(qpos)
    if cL is None or cR is None:
        return {"valid": False, "reason": f"missing grasp (cL={cL}, cR={cR})"}

    info = arm_motion_masks(qpos, v_thresh=v_thresh, g_thresh=g_thresh)
    active_both = info["mL"] | info["mR"]
    active_idx = np.flatnonzero(active_both)
    t_end = min(T - 1, int(active_idx[-1]) + 15) if len(active_idx) else T - 1

    # Causal barrier: both arms must finish grasping & lifting before synchronized insertion
    t_sync = min(t_end, max(cL, cR) + post_grasp_margin)
    if t_sync <= 1:
        return {"valid": False, "reason": f"degenerate t_sync={t_sync}"}

    aL_pre = _excise_arm_truly_idle(
        action[:, :7], info["mL"], cL, t_sync, approach_stride=approach_stride, min_idle_run=min_idle_run
    )
    aR_pre = _excise_arm_truly_idle(
        action[:, 7:14], info["mR"], cR, t_sync, approach_stride=approach_stride, min_idle_run=min_idle_run
    )

    # Right-align pre-barrier segments so both arms reach their t_sync ready pose simultaneously
    n_pre = max(len(aL_pre), len(aR_pre))
    if len(aL_pre) < n_pre:
        pad = np.repeat(aL_pre[:1], n_pre - len(aL_pre), axis=0)
        aL_pre = np.concatenate([pad, aL_pre], axis=0)
    if len(aR_pre) < n_pre:
        pad = np.repeat(aR_pre[:1], n_pre - len(aR_pre), axis=0)
        aR_pre = np.concatenate([pad, aR_pre], axis=0)

    a_pre = np.concatenate([aL_pre, aR_pre], axis=1)
    a_post = action[t_sync : t_end + 1]
    new_action = np.concatenate([a_pre, a_post], axis=0).astype(np.float32)

    return {
        "valid": True,
        "T_orig": T,
        "T_new": len(new_action),
        "t_sync_orig": int(t_sync),
        "n_pre": int(n_pre),
        "cL_orig": int(cL),
        "cR_orig": int(cR),
        "action": new_action,
    }


def run_physics_replay(
    physics: mujoco.Physics,
    task: InsertionTask,
    n_sub: int,
    peg0: np.ndarray,
    sock0: np.ndarray,
    actions: np.ndarray,
    render_top: bool = False,
) -> dict:
    """Execute open-loop action sequence in MuJoCo and record qpos, rewards, and optional top frames."""
    BOX_POSE[0] = np.concatenate([peg0, sock0])
    task.initialize_episode(physics)
    physics.forward()

    T = len(actions)
    qpos_out = np.zeros((T, 14), dtype=np.float32)
    qvel_out = np.zeros((T, 14), dtype=np.float32)
    rewards = np.zeros(T, dtype=np.int32)
    imgs = np.zeros((T, 480, 640, 3), dtype=np.uint8) if render_top else None

    for t in range(T):
        qpos_out[t] = task.get_qpos(physics)
        qvel_out[t] = task.get_qvel(physics)
        if render_top:
            imgs[t] = physics.render(height=480, width=640, camera_id="top")
        task.before_step(actions[t], physics)
        physics.step(n_sub)
        rewards[t] = int(task.get_reward(physics))

    return {
        "qpos": qpos_out,
        "qvel": qvel_out,
        "rewards": rewards,
        "max_reward": int(rewards.max()) if T > 0 else 0,
        "images_top": imgs,
    }


def make_insertion_physics(high_gain: bool = False) -> tuple[mujoco.Physics, InsertionTask, int]:
    xml_name = "bimanual_viperx_insertion_high_gain.xml" if high_gain else "bimanual_viperx_insertion.xml"
    physics = mujoco.Physics.from_xml_path(os.path.join(XML_DIR, xml_name))
    task = InsertionTask(random=False)
    n_sub = int(round(DT / physics.model.opt.timestep))
    return physics, task, n_sub
