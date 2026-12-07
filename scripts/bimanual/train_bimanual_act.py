#!/usr/bin/env python3
"""Train ACT on variable-length bimanual HDF5 datasets without modifying third_party/act.

Usage:
  python -u scripts/bimanual/train_bimanual_act.py \
      --dataset_dir data/sim_insertion_human_async_s1 \
      --task_name sim_insertion_human --ckpt_dir data/outputs/bimanual/ckpt_async_s1 \
      --policy_class ACT --kl_weight 10 --chunk_size 50 --hidden_dim 512 \
      --batch_size 8 --dim_feedforward 3200 --num_epochs 3000 --lr 1e-5 --seed 0 --temporal_agg
"""

from __future__ import annotations

import builtins
import os
import runpy
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "third_party", ROOT / "third_party" / "act"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import act.act_utils as act_utils  # noqa: E402
import act.constants as act_constants  # noqa: E402

sys.modules["constants"] = act_constants


def get_norm_stats_varlen(dataset_dir: str, num_episodes: int) -> dict:
    """Compute qpos/action normalization stats over variable-length episodes via concatenation."""
    all_qpos, all_action = [], []
    last_qpos = None
    for ep in range(num_episodes):
        path = os.path.join(dataset_dir, f"episode_{ep}.hdf5")
        with h5py.File(path, "r") as root:
            qpos = root["/observations/qpos"][()]
            action = root["/action"][()]
        all_qpos.append(torch.from_numpy(qpos))
        all_action.append(torch.from_numpy(action))
        last_qpos = qpos

    q_cat = torch.cat(all_qpos, dim=0)
    a_cat = torch.cat(all_action, dim=0)

    action_mean = a_cat.mean(dim=0, keepdim=True)
    action_std = torch.clip(a_cat.std(dim=0, keepdim=True), 1e-2, 10)
    qpos_mean = q_cat.mean(dim=0, keepdim=True)
    qpos_std = torch.clip(q_cat.std(dim=0, keepdim=True), 1e-2, 10)

    return {
        "action_mean": action_mean.numpy().squeeze(),
        "action_std": 2 * action_std.numpy().squeeze(),
        "qpos_mean": qpos_mean.numpy().squeeze(),
        "qpos_std": qpos_std.numpy().squeeze(),
        "example_qpos": last_qpos,
    }


class VarLenEpisodicDataset(torch.utils.data.Dataset):
    """Drop-in EpisodicDataset supporting variable-length episodes with uniform start_ts sampling."""

    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats, **_):
        super().__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.is_sim = True

        max_len = 500
        for p in sorted(Path(dataset_dir).glob("episode_*.hdf5")):
            with h5py.File(p, "r") as root:
                max_len = max(max_len, int(root["/action"].shape[0]))
        self.pad_len = max_len

    def __len__(self):
        return len(self.episode_ids)

    def __getitem__(self, index):
        episode_id = self.episode_ids[index]
        path = os.path.join(self.dataset_dir, f"episode_{episode_id}.hdf5")
        with h5py.File(path, "r") as root:
            action_shape = root["/action"].shape
            ep_len, act_dim = int(action_shape[0]), int(action_shape[1])
            start_ts = int(np.random.choice(ep_len))
            qpos = root["/observations/qpos"][start_ts]
            images = np.stack(
                [root[f"/observations/images/{c}"][start_ts] for c in self.camera_names], axis=0
            )
            action = root["/action"][start_ts:]

        padded = np.zeros((self.pad_len, act_dim), dtype=np.float32)
        padded[: len(action)] = action
        is_pad = np.zeros(self.pad_len, dtype=bool)
        is_pad[len(action) :] = True

        image_data = torch.from_numpy(images)
        image_data = torch.einsum("k h w c -> k c h w", image_data) / 255.0
        action_data = (torch.from_numpy(padded).float() - self.norm_stats["action_mean"]) / self.norm_stats[
            "action_std"
        ]
        qpos_data = (torch.from_numpy(qpos).float() - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        return image_data, qpos_data, action_data, torch.from_numpy(is_pad)


def main() -> None:
    dataset_dir = None
    if "--dataset_dir" in sys.argv:
        idx = sys.argv.index("--dataset_dir")
        dataset_dir = Path(sys.argv[idx + 1]).resolve()
        del sys.argv[idx : idx + 2]
    elif "--eval" not in sys.argv:
        sys.exit("--dataset_dir is required for training")

    if dataset_dir is not None:
        if not dataset_dir.is_dir():
            sys.exit(f"Dataset directory not found: {dataset_dir}")
        ep_files = sorted(dataset_dir.glob("episode_*.hdf5"), key=lambda p: int(p.stem.split("_")[1]))
        n_eps = len(ep_files)
        if n_eps == 0:
            sys.exit(f"No episode_*.hdf5 found in {dataset_dir}")
        for k in range(n_eps):
            if not (dataset_dir / f"episode_{k}.hdf5").exists():
                sys.exit(f"Non-contiguous episodes in {dataset_dir}: missing episode_{k}.hdf5")

        if "NUM_EPISODES" in os.environ:
            n_eps = min(n_eps, int(os.environ["NUM_EPISODES"]))

        for cfg in act_constants.SIM_TASK_CONFIGS.values():
            cfg["dataset_dir"] = str(dataset_dir)
            cfg["num_episodes"] = n_eps
        print(f"[train_bimanual_act] dataset_dir={dataset_dir} | num_episodes={n_eps}", flush=True)

    act_utils.get_norm_stats = get_norm_stats_varlen
    act_utils.EpisodicDataset = VarLenEpisodicDataset

    if os.environ.get("TSR_NO_RESUME", "1") == "1":
        _orig_input = builtins.input

        def _no_resume(prompt: str = "") -> str:
            if "Load checkpoint" in prompt:
                print("TSR_NO_RESUME=1 -> not loading existing checkpoint", flush=True)
                return "n"
            return _orig_input(prompt)

        builtins.input = _no_resume

    os.chdir(ROOT)
    script = ROOT / "third_party" / "act" / "imitate_episodes_ablation.py"
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
