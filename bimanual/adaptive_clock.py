"""Inference-time per-arm adaptive clock controller and rollout evaluator for bimanual ACT.

Implements Stage 4 of docs/ROADMAP.md without modifying third_party/act or bimanual/eval_rollout_async.py:
- Stage 4.1 complexity metric: lookahead directional inconsistency (I_cos with deadzone) + |dg|
- Non-privileged contact/holding proxy vs. privileged MuJoCo contact Oracle
- Hysteresis sync-lock state machine and online phase guardrail
- Supports both fixed-period re-query (temporal_agg=False) and time-grid-warped temporal_agg=True
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from dm_control import mujoco

from act.act_utils import sample_box_pose, sample_insertion_pose, set_seed
from act.constants import DT, XML_DIR
from act.sim_env import BOX_POSE, InsertionTask, TransferCubeTask
from bimanual.eval_rollout_async import load_act_policy_from_ckpt
from bimanual.metrics import detect_grasp_frames

VALID_MODES = (
    "fixed_1x",
    "global_fixed",
    "global_adaptive",
    "per_arm_complexity",
    "per_arm_proxy_lock",
    "per_arm_oracle_lock",
    "per_arm_nolock",
)


@dataclass
class ClockConfig:
    mode: str = "fixed_1x"
    s_min: float = 1.0
    s_max: float = 2.0
    s_sync: float = 1.0
    global_speed: float = 1.5
    temporal_agg: bool = False
    temporal_agg_k: float = 0.01
    re_query_period: int = 10

    # Complexity: I_cos (with norm deadzone) + |dg|
    lookahead_w: int = 12
    icos_deadzone: float = 0.005
    icos_ref: float = 0.25
    dg_thresh: float = 0.05

    # Active gating: joint + EEF + gripper motion
    v_joint_thresh: float = 0.004
    v_eef_thresh: float = 0.0005
    v_grip_thresh: float = 0.005

    # Non-privileged contact/holding proxy (D-group)
    track_err_thresh: float = 0.15
    g_cmd_close: float = 0.55
    g_hold_lo: float = 0.06
    g_hold_hi: float = 0.85
    g_res_min: float = 0.04
    hold_confirm_steps: int = 3

    # Sync-lock hysteresis state machine
    d_enter: float = 0.22
    d_exit: float = 0.27
    hyst_enter: int = 3
    hyst_exit: int = 8

    # Online phase guardrail
    max_phase_diff: float = 12.0


def extract_sim_contacts(physics: mujoco.Physics, task_name: str) -> dict[str, bool]:
    """Extract MuJoCo contact flags (for Oracle E-group and offline diagnostics ONLY)."""
    pair_set: set[tuple[str, str]] = set()
    for i_contact in range(physics.data.ncon):
        g1 = physics.model.id2name(physics.data.contact[i_contact].geom1, "geom")
        g2 = physics.model.id2name(physics.data.contact[i_contact].geom2, "geom")
        if g1 is not None and g2 is not None:
            pair_set.add((g1, g2))
            pair_set.add((g2, g1))

    if "sim_transfer_cube" in task_name:
        touch_L = ("red_box", "vx300s_left/10_left_gripper_finger") in pair_set
        touch_R = ("red_box", "vx300s_right/10_right_gripper_finger") in pair_set
        touch_table = ("red_box", "table") in pair_set
        return {
            "touch_L": touch_L,
            "touch_R": touch_R,
            "touch_table": touch_table,
            "sync_oracle": (touch_R and not touch_table) and touch_L,
        }

    touch_R = ("red_peg", "vx300s_right/10_right_gripper_finger") in pair_set
    touch_L = any((f"socket-{k}", "vx300s_left/10_left_gripper_finger") in pair_set for k in range(1, 5))
    peg_touch_table = ("red_peg", "table") in pair_set
    socket_touch_table = any((f"socket-{k}", "table") in pair_set for k in range(1, 5))
    peg_touch_socket = any(("red_peg", f"socket-{k}") in pair_set for k in range(1, 5))
    pin_touched = ("red_peg", "pin") in pair_set
    both_lifted = touch_L and touch_R and (not peg_touch_table) and (not socket_touch_table)
    return {
        "touch_L": touch_L,
        "touch_R": touch_R,
        "peg_touch_table": peg_touch_table,
        "socket_touch_table": socket_touch_table,
        "peg_touch_socket": peg_touch_socket,
        "pin_touched": pin_touched,
        "sync_oracle": both_lifted or peg_touch_socket,
    }


def get_eef_positions(
    physics: mujoco.Physics,
    left_body_id: int,
    right_body_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read 3D world positions of left and right gripper_link bodies."""
    return physics.data.xpos[left_body_id].copy(), physics.data.xpos[right_body_id].copy()


def interp_arm_chunk(
    q0_arm: torch.Tensor,
    chunk_arm: torch.Tensor,
    u: float,
) -> torch.Tensor:
    """Sample chunk_arm (H, 7) at continuous cursor u in [-1, H-1], exact when u is integer."""
    horizon = chunk_arm.shape[0]
    if u <= -1.0:
        return q0_arm
    if u >= horizon - 1.0:
        return chunk_arm[-1]
    idx_round = int(round(u))
    if abs(u - idx_round) < 1e-9 and 0 <= idx_round < horizon:
        return chunk_arm[idx_round]
    lo = math.floor(u)
    alpha = float(u - lo)
    p0 = q0_arm if lo < 0 else chunk_arm[lo]
    p1 = chunk_arm[lo + 1]
    return (1.0 - alpha) * p0 + alpha * p1


def _chunk_icos_and_dg(
    arm_seq: np.ndarray,
    g_obs: float,
    deadzone: float,
) -> tuple[float, float]:
    """Compute directional inconsistency I_cos (with norm deadzone) and gripper delta."""
    if len(arm_seq) == 0:
        return 0.0, 0.0
    g_seq = arm_seq[:, 6]
    dg = float(np.max(np.abs(g_seq - g_obs)))
    if len(g_seq) >= 2:
        dg = max(dg, float(np.max(np.abs(np.diff(g_seq)))))

    joints = arm_seq[:, :6]
    if len(joints) < 3:
        return 0.0, dg
    diffs = np.diff(joints, axis=0)
    norms = np.linalg.norm(diffs, axis=-1)
    icos_vals: list[float] = []
    for i in range(len(diffs) - 1):
        n1, n2 = float(norms[i]), float(norms[i + 1])
        if n1 <= deadzone or n2 <= deadzone:
            continue
        cos_sim = float(np.dot(diffs[i], diffs[i + 1]) / (n1 * n2))
        cos_sim = max(-1.0, min(1.0, cos_sim))
        icos_vals.append(1.0 - cos_sim)
    return (float(max(icos_vals)) if icos_vals else 0.0), dg


def compute_arm_complexity(
    chunk_unnorm: np.ndarray,
    qpos_obs: np.ndarray,
    cursor_L: float,
    cursor_R: float,
    cfg: ClockConfig,
) -> dict[str, float]:
    """Compute per-arm and global lookahead complexity from unnormalized predicted chunk."""
    horizon = len(chunk_unnorm)
    sL = max(0, min(horizon - 1, int(math.floor(cursor_L + 1.0))))
    sR = max(0, min(horizon - 1, int(math.floor(cursor_R + 1.0))))
    eL = min(horizon, sL + cfg.lookahead_w)
    eR = min(horizon, sR + cfg.lookahead_w)

    icos_L, dg_L = _chunk_icos_and_dg(chunk_unnorm[sL:eL, :7], float(qpos_obs[6]), cfg.icos_deadzone)
    icos_R, dg_R = _chunk_icos_and_dg(chunk_unnorm[sR:eR, 7:14], float(qpos_obs[13]), cfg.icos_deadzone)

    # Global lookahead on full 12-DoF arm joints
    sG = min(sL, sR)
    eG = min(horizon, sG + cfg.lookahead_w)
    g_joints = np.concatenate([chunk_unnorm[sG:eG, :6], chunk_unnorm[sG:eG, 7:13]], axis=-1)
    if len(g_joints) >= 3:
        diffs = np.diff(g_joints, axis=0)
        norms = np.linalg.norm(diffs, axis=-1)
        g_vals = []
        for i in range(len(diffs) - 1):
            n1, n2 = float(norms[i]), float(norms[i + 1])
            if n1 <= cfg.icos_deadzone or n2 <= cfg.icos_deadzone:
                continue
            c = max(-1.0, min(1.0, float(np.dot(diffs[i], diffs[i + 1]) / (n1 * n2))))
            g_vals.append(1.0 - c)
        icos_G = float(max(g_vals)) if g_vals else 0.0
    else:
        icos_G = 0.0

    return {
        "icos_L": icos_L,
        "dg_L": dg_L,
        "icos_R": icos_R,
        "dg_R": dg_R,
        "icos_G": icos_G,
        "dg_G": max(dg_L, dg_R),
    }


def _map_complexity_to_speed(icos: float, dg: float, is_active: bool, cfg: ClockConfig) -> float:
    if not is_active:
        return cfg.s_max
    if dg > cfg.dg_thresh:
        return cfg.s_min
    ratio = min(1.0, max(0.0, icos / max(cfg.icos_ref, 1e-6)))
    return float(cfg.s_max - (cfg.s_max - cfg.s_min) * ratio)


class AdaptiveClockController:
    """Episode-level state machine for per-arm clocks, holding proxy, and hysteresis sync-lock."""

    def __init__(self, cfg: ClockConfig):
        if cfg.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{cfg.mode}'; expected one of {VALID_MODES}")
        self.cfg = cfg
        self.prev_qpos: np.ndarray | None = None
        self.prev_eef_L: np.ndarray | None = None
        self.prev_eef_R: np.ndarray | None = None
        self.prev_cmd: np.ndarray | None = None

        self.tau_L: float = 0.0
        self.tau_R: float = 0.0
        self.hold_cnt_L: int = 0
        self.hold_cnt_R: int = 0
        self.sync_locked: bool = False
        self.enter_cnt: int = 0
        self.exit_cnt: int = 0
        self.sync_switches: int = 0

    def record_cmd(self, cmd_action: np.ndarray) -> None:
        self.prev_cmd = np.asarray(cmd_action, dtype=np.float64).copy()

    def _update_hold_counter(self, cnt: int, g_obs: float, g_cmd: float) -> tuple[int, bool]:
        cfg = self.cfg
        cond = (
            g_cmd <= cfg.g_cmd_close
            and cfg.g_hold_lo <= g_obs <= cfg.g_hold_hi
            and (g_obs - g_cmd) >= cfg.g_res_min
        )
        new_cnt = (cnt + 1) if cond else 0
        return new_cnt, (new_cnt >= cfg.hold_confirm_steps)

    def step_rates(
        self,
        qpos_obs: np.ndarray,
        eef_L: np.ndarray,
        eef_R: np.ndarray,
        chunk_unnorm: np.ndarray,
        cursor_L: float,
        cursor_R: float,
        oracle_contacts: dict[str, bool],
    ) -> tuple[float, float, dict[str, float | bool]]:
        cfg = self.cfg
        q = np.asarray(qpos_obs, dtype=np.float64)

        if self.prev_qpos is None:
            active_L = True
            active_R = True
        else:
            vj_L = float(np.linalg.norm(q[:6] - self.prev_qpos[:6]))
            vj_R = float(np.linalg.norm(q[7:13] - self.prev_qpos[7:13]))
            vg_L = abs(float(q[6] - self.prev_qpos[6]))
            vg_R = abs(float(q[13] - self.prev_qpos[13]))
            ve_L = float(np.linalg.norm(eef_L - self.prev_eef_L))
            ve_R = float(np.linalg.norm(eef_R - self.prev_eef_R))
            active_L = (vj_L > cfg.v_joint_thresh) or (ve_L > cfg.v_eef_thresh) or (vg_L > cfg.v_grip_thresh)
            active_R = (vj_R > cfg.v_joint_thresh) or (ve_R > cfg.v_eef_thresh) or (vg_R > cfg.v_grip_thresh)

        if self.prev_cmd is None:
            track_err_L = 0.0
            track_err_R = 0.0
            g_cmd_L = float(q[6])
            g_cmd_R = float(q[13])
        else:
            track_err_L = float(np.linalg.norm(self.prev_cmd[:6] - q[:6]))
            track_err_R = float(np.linalg.norm(self.prev_cmd[7:13] - q[7:13]))
            g_cmd_L = float(self.prev_cmd[6])
            g_cmd_R = float(self.prev_cmd[13])

        self.hold_cnt_L, hold_proxy_L = self._update_hold_counter(self.hold_cnt_L, float(q[6]), g_cmd_L)
        self.hold_cnt_R, hold_proxy_R = self._update_hold_counter(self.hold_cnt_R, float(q[13]), g_cmd_R)

        d_LR = float(np.linalg.norm(eef_L - eef_R))
        if cfg.mode == "per_arm_oracle_lock":
            want_lock = bool(oracle_contacts["sync_oracle"])
            want_unlock = not want_lock
        else:
            want_lock = bool(hold_proxy_L and hold_proxy_R and d_LR <= cfg.d_enter)
            want_unlock = (not hold_proxy_L) or (not hold_proxy_R) or (d_LR >= cfg.d_exit)

        prev_lock = self.sync_locked
        if not self.sync_locked:
            self.enter_cnt = (self.enter_cnt + 1) if want_lock else 0
            if self.enter_cnt >= cfg.hyst_enter:
                self.sync_locked = True
                self.enter_cnt = 0
                self.exit_cnt = 0
        else:
            self.exit_cnt = (self.exit_cnt + 1) if want_unlock else 0
            if self.exit_cnt >= cfg.hyst_exit:
                self.sync_locked = False
                self.exit_cnt = 0
                self.enter_cnt = 0
        if self.sync_locked != prev_lock:
            self.sync_switches += 1

        comp = compute_arm_complexity(chunk_unnorm, q, cursor_L, cursor_R, cfg)

        if cfg.mode == "fixed_1x":
            s_L, s_R = 1.0, 1.0
        elif cfg.mode == "global_fixed":
            s_L, s_R = float(cfg.global_speed), float(cfg.global_speed)
        elif cfg.mode == "global_adaptive":
            s_g = _map_complexity_to_speed(comp["icos_G"], comp["dg_G"], active_L or active_R, cfg)
            s_L, s_R = s_g, s_g
        else:
            s_L = _map_complexity_to_speed(comp["icos_L"], comp["dg_L"], active_L, cfg)
            s_R = _map_complexity_to_speed(comp["icos_R"], comp["dg_R"], active_R, cfg)
            if cfg.mode in ("per_arm_proxy_lock", "per_arm_oracle_lock"):
                if track_err_L > cfg.track_err_thresh:
                    s_L = min(s_L, cfg.s_min)
                if track_err_R > cfg.track_err_thresh:
                    s_R = min(s_R, cfg.s_min)
                if self.sync_locked:
                    s_L, s_R = float(cfg.s_sync), float(cfg.s_sync)
                    tau_mid = 0.5 * (self.tau_L + self.tau_R)
                    self.tau_L, self.tau_R = tau_mid, tau_mid

            if cfg.mode != "per_arm_nolock" and math.isfinite(cfg.max_phase_diff):
                if (self.tau_L - self.tau_R) >= cfg.max_phase_diff:
                    s_L = min(s_L, s_R, 1.0)
                elif (self.tau_R - self.tau_L) >= cfg.max_phase_diff:
                    s_R = min(s_R, s_L, 1.0)

        self.tau_L += s_L
        self.tau_R += s_R
        self.prev_qpos = q.copy()
        self.prev_eef_L = eef_L.copy()
        self.prev_eef_R = eef_R.copy()

        return s_L, s_R, {
            "active_L": active_L,
            "active_R": active_R,
            "track_err_L": track_err_L,
            "track_err_R": track_err_R,
            "hold_proxy_L": hold_proxy_L,
            "hold_proxy_R": hold_proxy_R,
            "g_obs_L": float(q[6]),
            "g_obs_R": float(q[13]),
            "g_cmd_L": g_cmd_L,
            "g_cmd_R": g_cmd_R,
            "d_LR": d_LR,
            "sync_locked": self.sync_locked,
            "phase_diff": abs(self.tau_L - self.tau_R),
            "icos_L": comp["icos_L"],
            "icos_R": comp["icos_R"],
        }


def _fill_temporal_agg_arm(
    buf: torch.Tensor,
    pop: torch.Tensor,
    t: int,
    q0_arm: torch.Tensor,
    chunk_arm: torch.Tensor,
    speed: float,
    exact_1x: bool,
) -> None:
    """Write an arm's speed-warped predicted chunk onto future real-time env indices."""
    horizon = chunk_arm.shape[0]
    buf_len = buf.shape[1]
    if exact_1x:
        end = min(buf_len, t + horizon)
        n = end - t
        buf[t, t:end] = chunk_arm[:n]
        pop[t, t:end] = True
        return

    k = 0
    while t + k < buf_len:
        u = (k + 1) * speed - 1.0
        if u > horizon - 1.0 + 1e-9:
            break
        buf[t, t + k] = interp_arm_chunk(q0_arm, chunk_arm, u)
        pop[t, t + k] = True
        k += 1


def _aggregate_arm_action(
    buf: torch.Tensor,
    pop: torch.Tensor,
    t: int,
    temporal_agg_k: float,
) -> torch.Tensor:
    """Aggregate populated predictions at step t using float64 exponential weights."""
    mask = pop[:, t]
    actions_curr = buf[mask, t]
    exp_w = np.exp(-temporal_agg_k * np.arange(len(actions_curr)))
    exp_w_t = torch.from_numpy(exp_w / exp_w.sum()).to(device=actions_curr.device).unsqueeze(1)
    return (actions_curr * exp_w_t).sum(dim=0, keepdim=True)


def _compute_proxy_stats(counts: dict[str, int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for side in ("L", "R"):
        tp = counts[f"tp_{side}"]
        fp = counts[f"fp_{side}"]
        fn = counts[f"fn_{side}"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        out[f"prec_{side}"] = prec
        out[f"rec_{side}"] = rec
        out[f"f1_{side}"] = f1
    tp_all = counts["tp_L"] + counts["tp_R"]
    fp_all = counts["fp_L"] + counts["fp_R"]
    fn_all = counts["fn_L"] + counts["fn_R"]
    p_all = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    r_all = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
    out["prec_all"] = p_all
    out["rec_all"] = r_all
    out["f1_all"] = (2.0 * p_all * r_all / (p_all + r_all)) if (p_all + r_all) > 0 else 0.0
    return out


def rollout_adaptive_clock(
    ckpt_dir: str | Path,
    cfg: ClockConfig,
    ckpt_name: str = "policy_last.ckpt",
    task_name: str = "sim_insertion_human",
    high_gain: bool = True,
    num_rollouts: int = 20,
    max_timesteps: int | None = None,
    seed: int = 1000,
    label: str = "adaptive_clock",
    out_npz: str | Path | None = None,
) -> dict:
    """Run closed-loop rollouts under ClockConfig with full paired initial-pose parity."""
    set_seed(seed)
    policy, stats, policy_cfg = load_act_policy_from_ckpt(ckpt_dir, ckpt_name=ckpt_name)
    num_queries = int(policy_cfg["num_queries"])

    if "sim_transfer_cube" in task_name:
        xml_name = "bimanual_viperx_transfer_cube_high_gain.xml" if high_gain else "bimanual_viperx_transfer_cube.xml"
        task = TransferCubeTask(random=False)
        default_max_t = 400
    elif "sim_insertion" in task_name:
        xml_name = "bimanual_viperx_insertion_high_gain.xml" if high_gain else "bimanual_viperx_insertion.xml"
        task = InsertionTask(random=False)
        default_max_t = 500
    else:
        raise ValueError(f"Unsupported task_name: {task_name}")

    max_timesteps = int(default_max_t if max_timesteps is None else max_timesteps)
    physics = mujoco.Physics.from_xml_path(os.path.join(XML_DIR, xml_name))
    n_sub = int(round(DT / physics.model.opt.timestep))
    left_body_id = physics.model.name2id("vx300s_left/gripper_link", "body")
    right_body_id = physics.model.name2id("vx300s_right/gripper_link", "body")

    qpos_mean = stats["qpos_mean"]
    qpos_std = stats["qpos_std"]
    action_mean = stats["action_mean"]
    action_std = stats["action_std"]
    action_mean_t = torch.from_numpy(action_mean).float().cuda()
    action_std_t = torch.from_numpy(action_std).float().cuda()

    qpos_trajs: list[np.ndarray] = []
    reward_trajs: list[np.ndarray] = []
    max_rewards: list[int] = []
    success_steps: list[int] = []
    init_poses: list[np.ndarray] = []

    ep_sL_means, ep_sR_means, ep_sync_fracs, ep_sync_switches = [], [], [], []
    ep_max_phase_diffs, ep_obj_drops = [], []
    eef_dist_r2, eef_dist_r3 = [], []
    proxy_counts = {"tp_L": 0, "fp_L": 0, "fn_L": 0, "tp_R": 0, "fp_R": 0, "fn_R": 0}
    grip_obs_touch, grip_cmd_touch, grip_res_touch = [], [], []
    grip_obs_notouch, grip_cmd_notouch, grip_res_notouch = [], [], []

    print(
        f"[{label}] mode={cfg.mode} | ckpt={Path(ckpt_dir) / ckpt_name} | task={task_name} | "
        f"H={num_queries} | temporal_agg={cfg.temporal_agg} | re_query={cfg.re_query_period} | "
        f"seed={seed} | rollouts={num_rollouts}",
        flush=True,
    )

    for r_idx in range(num_rollouts):
        t_start = time.time()
        if "sim_transfer_cube" in task_name:
            pose0 = np.asarray(sample_box_pose(), dtype=np.float64)
        else:
            pose0 = np.concatenate(sample_insertion_pose()).astype(np.float64)
        init_poses.append(pose0.copy())
        BOX_POSE[0] = pose0
        task.initialize_episode(physics)
        physics.forward()

        ctrl = AdaptiveClockController(cfg)
        if cfg.temporal_agg:
            buf_L = torch.zeros([max_timesteps, max_timesteps + num_queries, 7], device="cuda")
            buf_R = torch.zeros([max_timesteps, max_timesteps + num_queries, 7], device="cuda")
            pop_L = torch.zeros([max_timesteps, max_timesteps + num_queries], dtype=torch.bool, device="cuda")
            pop_R = torch.zeros([max_timesteps, max_timesteps + num_queries], dtype=torch.bool, device="cuda")

        qpos_list: list[np.ndarray] = []
        rewards: list[int] = []
        sL_hist, sR_hist, sync_hist, phase_hist = [], [], [], []
        chunk_norm: torch.Tensor | None = None
        chunk_unnorm: np.ndarray | None = None
        q0_norm_t: torch.Tensor | None = None
        u_L = -1.0
        u_R = -1.0
        steps_since_query = cfg.re_query_period
        prev_rew = 0
        obj_drops = 0

        with torch.inference_mode():
            for t in range(max_timesteps):
                qpos_np = task.get_qpos(physics)
                eef_L, eef_R = get_eef_positions(physics, left_body_id, right_body_id)
                oracle_c = extract_sim_contacts(physics, task_name)
                need_query = (
                    cfg.temporal_agg
                    or chunk_norm is None
                    or steps_since_query >= cfg.re_query_period
                    or u_L >= num_queries - 1.0 - 1e-6
                    or u_R >= num_queries - 1.0 - 1e-6
                )
                if need_query:
                    img_top = physics.render(height=480, width=640, camera_id="top")
                    qpos_t = torch.from_numpy((qpos_np - qpos_mean) / qpos_std).float().cuda().unsqueeze(0)
                    img_t = (
                        torch.from_numpy(img_top / 255.0)
                        .float()
                        .cuda()
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .permute(0, 1, 4, 2, 3)
                    )
                    all_actions = policy(qpos_t, img_t)
                    chunk_norm = all_actions[0]  # (H, 14)
                    chunk_unnorm = (chunk_norm * action_std_t + action_mean_t).cpu().numpy()
                    q0_norm_t = torch.from_numpy((qpos_np - action_mean) / action_std).float().cuda()
                    u_L = -1.0
                    u_R = -1.0
                    steps_since_query = 0

                s_L, s_R, diag = ctrl.step_rates(
                    qpos_obs=qpos_np,
                    eef_L=eef_L,
                    eef_R=eef_R,
                    chunk_unnorm=chunk_unnorm,
                    cursor_L=u_L,
                    cursor_R=u_R,
                    oracle_contacts=oracle_c,
                )

                if cfg.temporal_agg:
                    exact_1x = cfg.mode == "fixed_1x"
                    _fill_temporal_agg_arm(buf_L, pop_L, t, q0_norm_t[:7], chunk_norm[:, :7], s_L, exact_1x)
                    _fill_temporal_agg_arm(buf_R, pop_R, t, q0_norm_t[7:], chunk_norm[:, 7:], s_R, exact_1x)
                    raw_L = _aggregate_arm_action(buf_L, pop_L, t, cfg.temporal_agg_k)
                    raw_R = _aggregate_arm_action(buf_R, pop_R, t, cfg.temporal_agg_k)
                    raw_action = torch.cat([raw_L, raw_R], dim=-1)
                else:
                    u_L = min(float(num_queries - 1), u_L + s_L)
                    u_R = min(float(num_queries - 1), u_R + s_R)
                    raw_L = interp_arm_chunk(q0_norm_t[:7], chunk_norm[:, :7], u_L)
                    raw_R = interp_arm_chunk(q0_norm_t[7:], chunk_norm[:, 7:], u_R)
                    raw_action = torch.cat([raw_L, raw_R], dim=-1).unsqueeze(0)

                steps_since_query += 1
                action = raw_action.squeeze(0).cpu().numpy() * action_std + action_mean
                ctrl.record_cmd(action)

                task.before_step(action, physics)
                physics.step(n_sub)
                rew = int(task.get_reward(physics))

                if prev_rew >= 2 and rew < 2:
                    obj_drops += 1
                prev_rew = rew
                if rew == 2:
                    eef_dist_r2.append(float(diag["d_LR"]))
                elif rew == 3:
                    eef_dist_r3.append(float(diag["d_LR"]))

                # Proxy vs Oracle gripper-contact confusion & raw distributions (skip t=0 before first cmd)
                if t > 0:
                    for side, pk, ok in (("L", "hold_proxy_L", "touch_L"), ("R", "hold_proxy_R", "touch_R")):
                        p_val = bool(diag[pk])
                        o_val = bool(oracle_c[ok])
                        if p_val and o_val:
                            proxy_counts[f"tp_{side}"] += 1
                        elif p_val and not o_val:
                            proxy_counts[f"fp_{side}"] += 1
                        elif (not p_val) and o_val:
                            proxy_counts[f"fn_{side}"] += 1
                        g_o = float(diag[f"g_obs_{side}"])
                        g_c = float(diag[f"g_cmd_{side}"])
                        g_r = g_o - g_c
                        if o_val:
                            grip_obs_touch.append(g_o)
                            grip_cmd_touch.append(g_c)
                            grip_res_touch.append(g_r)
                        else:
                            grip_obs_notouch.append(g_o)
                            grip_cmd_notouch.append(g_c)
                            grip_res_notouch.append(g_r)

                sL_hist.append(s_L)
                sR_hist.append(s_R)
                sync_hist.append(1.0 if diag["sync_locked"] else 0.0)
                phase_hist.append(float(diag["phase_diff"]))
                qpos_list.append(qpos_np)
                rewards.append(rew)
                if rew >= task.max_reward:
                    qpos_list.append(task.get_qpos(physics))
                    break

        q_arr = np.asarray(qpos_list, dtype=np.float32)
        r_arr = np.asarray(rewards, dtype=np.int32)
        mr = int(r_arr.max()) if len(r_arr) else 0
        qpos_trajs.append(q_arr)
        reward_trajs.append(r_arr)
        max_rewards.append(mr)
        success_steps.append(int(len(r_arr)) if mr >= task.max_reward else -1)

        ep_sL_means.append(float(np.mean(sL_hist)) if sL_hist else 1.0)
        ep_sR_means.append(float(np.mean(sR_hist)) if sR_hist else 1.0)
        ep_sync_fracs.append(float(np.mean(sync_hist)) if sync_hist else 0.0)
        ep_sync_switches.append(int(ctrl.sync_switches))
        ep_max_phase_diffs.append(float(max(phase_hist)) if phase_hist else 0.0)
        ep_obj_drops.append(int(obj_drops))

        cL, cR = detect_grasp_frames(q_arr)
        gap_str = f"{abs(cR - cL):3d}" if (cL is not None and cR is not None) else " --"
        succ_so_far = sum(m >= task.max_reward for m in max_rewards)
        dt_ep = time.time() - t_start
        print(
            f"  [{label}] {r_idx + 1:3d}/{num_rollouts} ({dt_ep:.1f}s) | max_r={mr} len={len(r_arr):3d} | "
            f"s=({ep_sL_means[-1]:.2f},{ep_sR_means[-1]:.2f}) sync={ep_sync_fracs[-1]*100:4.0f}% | "
            f"|gap|={gap_str} | succ={succ_so_far}/{r_idx + 1} ({succ_so_far / (r_idx + 1) * 100:.0f}%)",
            flush=True,
        )

    del policy
    torch.cuda.empty_cache()

    mean_sL = float(np.mean(ep_sL_means)) if ep_sL_means else 1.0
    mean_sR = float(np.mean(ep_sR_means)) if ep_sR_means else 1.0
    proxy_stats = _compute_proxy_stats(proxy_counts)
    grip_diag = {
        "n_touch": len(grip_obs_touch),
        "n_notouch": len(grip_obs_notouch),
        "touch_g_obs_q": np.quantile(grip_obs_touch, [0.1, 0.5, 0.9]).tolist() if grip_obs_touch else [],
        "touch_g_cmd_q": np.quantile(grip_cmd_touch, [0.1, 0.5, 0.9]).tolist() if grip_cmd_touch else [],
        "touch_g_res_q": np.quantile(grip_res_touch, [0.1, 0.5, 0.9]).tolist() if grip_res_touch else [],
        "notouch_g_obs_q": np.quantile(grip_obs_notouch, [0.1, 0.5, 0.9]).tolist() if grip_obs_notouch else [],
        "notouch_g_cmd_q": np.quantile(grip_cmd_notouch, [0.1, 0.5, 0.9]).tolist() if grip_cmd_notouch else [],
        "notouch_g_res_q": np.quantile(grip_res_notouch, [0.1, 0.5, 0.9]).tolist() if grip_res_notouch else [],
        "d_LR_r2_q": np.quantile(eef_dist_r2, [0.1, 0.5, 0.9]).tolist() if eef_dist_r2 else [],
        "d_LR_r3_q": np.quantile(eef_dist_r3, [0.1, 0.5, 0.9]).tolist() if eef_dist_r3 else [],
    }

    result = {
        "label": label,
        "task_name": task_name,
        "ckpt": str(Path(ckpt_dir) / ckpt_name),
        "high_gain": high_gain,
        "seed": int(seed),
        "num_queries": num_queries,
        "config": asdict(cfg),
        "init_poses": np.asarray(init_poses, dtype=np.float64),
        "qpos_trajs": qpos_trajs,
        "reward_trajs": reward_trajs,
        "max_rewards": np.asarray(max_rewards, dtype=np.int32),
        "success_steps": np.asarray(success_steps, dtype=np.int32),
        "mean_sL": mean_sL,
        "mean_sR": mean_sR,
        "mean_speed": 0.5 * (mean_sL + mean_sR),
        "sync_locked_frac": float(np.mean(ep_sync_fracs)) if ep_sync_fracs else 0.0,
        "mean_sync_switches": float(np.mean(ep_sync_switches)) if ep_sync_switches else 0.0,
        "max_phase_diff_mean": float(np.mean(ep_max_phase_diffs)) if ep_max_phase_diffs else 0.0,
        "obj_drops_total": int(sum(ep_obj_drops)),
        "proxy_counts": proxy_counts,
        "proxy_stats": proxy_stats,
        "grip_diag": grip_diag,
    }

    if out_npz is not None:
        out_path = Path(out_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            qpos_trajs=np.array(qpos_trajs, dtype=object),
            reward_trajs=np.array(reward_trajs, dtype=object),
            max_rewards=result["max_rewards"],
            success_steps=result["success_steps"],
            init_poses=result["init_poses"],
            ep_sL_means=np.asarray(ep_sL_means, dtype=np.float64),
            ep_sR_means=np.asarray(ep_sR_means, dtype=np.float64),
            ep_sync_fracs=np.asarray(ep_sync_fracs, dtype=np.float64),
            ep_sync_switches=np.asarray(ep_sync_switches, dtype=np.int32),
            ep_max_phase_diffs=np.asarray(ep_max_phase_diffs, dtype=np.float64),
            ep_obj_drops=np.asarray(ep_obj_drops, dtype=np.int32),
            label=np.array(label),
            task_name=np.array(task_name),
            mode=np.array(cfg.mode),
            high_gain=np.array(high_gain),
            temporal_agg=np.array(cfg.temporal_agg),
            seed=np.array(int(seed)),
            num_queries=np.array(num_queries),
        )
    return result
