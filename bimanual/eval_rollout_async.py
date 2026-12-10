"""Load ACT / DemoSpeedup checkpoints and collect closed-loop rollout trajectories."""

from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from dm_control import mujoco

from act.act_utils import sample_box_pose, sample_insertion_pose, set_seed
from act.constants import DT, XML_DIR
from act.policy import ACTPolicy
from act.sim_env import BOX_POSE, InsertionTask, TransferCubeTask
from bimanual.metrics import detect_grasp_frames


def load_act_policy_from_ckpt(
    ckpt_dir: str | Path,
    ckpt_name: str = "policy_last.ckpt",
    camera_names: list[str] | None = None,
) -> tuple[ACTPolicy, dict, dict]:
    """Load ACTPolicy and dataset_stats.pkl, inferring num_queries and hidden_dim from weights."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_path = ckpt_dir / ckpt_name
    stats_path = ckpt_dir / "dataset_stats.pkl"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing stats: {stats_path}")

    state_dict = torch.load(ckpt_path, map_location="cpu")
    num_queries, hidden_dim = state_dict["model.query_embed.weight"].shape
    camera_names = camera_names or ["top"]

    policy_config = {
        "lr": 1e-5,
        "num_queries": int(num_queries),
        "kl_weight": 10,
        "hidden_dim": int(hidden_dim),
        "dim_feedforward": 3200,
        "lr_backbone": 1e-5,
        "backbone": "resnet18",
        "enc_layers": 4,
        "dec_layers": 7,
        "nheads": 8,
        "camera_names": camera_names,
    }

    old_argv = sys.argv[:]
    try:
        sys.argv = [
            "eval_rollout_async",
            "--ckpt_dir",
            str(ckpt_dir),
            "--policy_class",
            "ACT",
            "--task_name",
            "sim_insertion_human",
            "--seed",
            "0",
            "--num_epochs",
            "3000",
        ]
        policy = ACTPolicy(policy_config)
    finally:
        sys.argv = old_argv

    policy.load_state_dict(state_dict)
    policy.cuda()
    policy.eval()

    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
    return policy, stats, policy_config


def rollout_policy(
    ckpt_dir: str | Path,
    ckpt_name: str = "policy_last.ckpt",
    task_name: str = "sim_insertion_human",
    high_gain: bool = True,
    num_rollouts: int = 100,
    max_timesteps: int | None = None,
    temporal_agg: bool = True,
    temporal_agg_k: float = 0.01,
    seed: int = 1000,
    label: str = "policy",
    out_npz: str | Path | None = None,
) -> dict:
    """Run closed-loop rollouts with bit-for-bit parity to imitate_episodes_ablation.eval_bc."""
    set_seed(seed)
    policy, stats, policy_cfg = load_act_policy_from_ckpt(ckpt_dir, ckpt_name=ckpt_name)
    num_queries = int(policy_cfg["num_queries"])
    query_frequency = 1 if temporal_agg else num_queries
    state_dim = 14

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

    qpos_mean = stats["qpos_mean"]
    qpos_std = stats["qpos_std"]
    action_mean = stats["action_mean"]
    action_std = stats["action_std"]

    qpos_trajs: list[np.ndarray] = []
    reward_trajs: list[np.ndarray] = []
    max_rewards: list[int] = []
    success_steps: list[int] = []
    init_poses: list[np.ndarray] = []

    print(
        f"[{label}] ckpt={Path(ckpt_dir) / ckpt_name} | task={task_name} | num_queries={num_queries} | "
        f"high_gain={high_gain} | temporal_agg={temporal_agg} | seed={seed} | rollouts={num_rollouts}",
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

        if temporal_agg:
            all_time_actions = torch.zeros(
                [max_timesteps, max_timesteps + num_queries, state_dim],
                device="cuda",
            )

        qpos_list: list[np.ndarray] = []
        rewards: list[int] = []
        all_actions = None

        with torch.inference_mode():
            for t in range(max_timesteps):
                qpos_np = task.get_qpos(physics)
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

                if t % query_frequency == 0:
                    all_actions = policy(qpos_t, img_t)
                if temporal_agg:
                    all_time_actions[[t], t : t + num_queries] = all_actions
                    actions_curr = all_time_actions[:, t]
                    populated = torch.all(actions_curr != 0, dim=1)
                    actions_curr = actions_curr[populated]
                    # Match imitate_episodes_ablation.py:588 (float64 weights for exact parity)
                    exp_w = np.exp(-temporal_agg_k * np.arange(len(actions_curr)))
                    exp_w = torch.from_numpy(exp_w / exp_w.sum()).cuda().unsqueeze(1)
                    raw_action = (actions_curr * exp_w).sum(dim=0, keepdim=True)
                else:
                    raw_action = all_actions[:, t % query_frequency]

                action = raw_action.squeeze(0).cpu().numpy() * action_std + action_mean
                task.before_step(action, physics)
                physics.step(n_sub)
                rew = int(task.get_reward(physics))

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

        cL, cR = detect_grasp_frames(q_arr)
        gap_str = f"{abs(cR - cL):3d}" if (cL is not None and cR is not None) else " --"
        succ_so_far = sum(m >= task.max_reward for m in max_rewards)
        dt_ep = time.time() - t_start
        print(
            f"  [{label}] {r_idx + 1:3d}/{num_rollouts} ({dt_ep:.1f}s) | max_r={mr} len={len(r_arr):3d} | "
            f"L_close={str(cL):>4s} R_close={str(cR):>4s} |gap|={gap_str} | "
            f"succ={succ_so_far}/{r_idx + 1} ({succ_so_far / (r_idx + 1) * 100:.0f}%)",
            flush=True,
        )

    del policy
    torch.cuda.empty_cache()

    result = {
        "label": label,
        "task_name": task_name,
        "ckpt": str(Path(ckpt_dir) / ckpt_name),
        "high_gain": high_gain,
        "temporal_agg": temporal_agg,
        "seed": int(seed),
        "num_queries": num_queries,
        "init_poses": np.asarray(init_poses, dtype=np.float64),
        "qpos_trajs": qpos_trajs,
        "reward_trajs": reward_trajs,
        "max_rewards": np.asarray(max_rewards, dtype=np.int32),
        "success_steps": np.asarray(success_steps, dtype=np.int32),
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
            label=np.array(label),
            task_name=np.array(task_name),
            high_gain=np.array(high_gain),
            temporal_agg=np.array(temporal_agg),
            seed=np.array(int(seed)),
            num_queries=np.array(num_queries),
        )
    return result


def rollout_insertion_policy(
    ckpt_dir: str | Path,
    ckpt_name: str = "policy_last.ckpt",
    high_gain: bool = False,
    num_rollouts: int = 20,
    max_timesteps: int = 500,
    temporal_agg: bool = True,
    seed: int = 1000,
    label: str = "policy",
    out_npz: str | Path | None = None,
) -> dict:
    """Backward-compatible wrapper around rollout_policy for sim_insertion_human."""
    return rollout_policy(
        ckpt_dir=ckpt_dir,
        ckpt_name=ckpt_name,
        task_name="sim_insertion_human",
        high_gain=high_gain,
        num_rollouts=num_rollouts,
        max_timesteps=max_timesteps,
        temporal_agg=temporal_agg,
        seed=seed,
        label=label,
        out_npz=out_npz,
    )
