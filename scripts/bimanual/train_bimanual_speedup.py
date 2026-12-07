#!/usr/bin/env python3
"""Train ACT with DemoSpeedup 2/4 compression using either original /labels or custom per-arm labels.

Does NOT modify third_party/act. When --label_npz is omitted, runs the exact unmodified
DemoSpeedup baseline; when --label_npz is supplied, injects the chosen {0, 1} labels cleanly
into EpisodicDataset while keeping get_norm_stats and process_action_label(low_v=2, high_v=4)
100% identical.

Usage:
  python -u scripts/bimanual/train_bimanual_speedup.py \
      --dataset_dir /home/lee/projects/demospeedup/aloha/data/sim_insertion_human \
      --label_npz data/outputs/bimanual/option1/per_arm_labels_50ep.npz \
      --label_key labels_budget_matched \
      --ckpt_dir data/outputs/bimanual/option1/ckpt_bimanual_matched_s0 \
      --task_name sim_insertion_human --policy_class ACT \
      --kl_weight 10 --chunk_size 25 --hidden_dim 512 \
      --batch_size 8 --dim_feedforward 3200 --num_epochs 3000 --lr 1e-5 \
      --seed 0 --temporal_agg --speedup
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


def _pop_flag(flag: str, default: str | None = None) -> str | None:
    if flag in sys.argv:
        idx = sys.argv.index(flag)
        if idx + 1 >= len(sys.argv):
            sys.exit(f"{flag} requires a value")
        val = sys.argv[idx + 1]
        del sys.argv[idx : idx + 2]
        return val
    return default


def _make_custom_dataset_cls(custom_labels: list[np.ndarray]):
    BaseDataset = act_utils.EpisodicDataset

    class CustomLabelEpisodicDataset(BaseDataset):
        """Identical to act_utils.EpisodicDataset except speedup reads in-memory custom labels."""

        def __getitem__(self, index):
            episode_id = self.episode_ids[index]
            dataset_path = os.path.join(self.dataset_dir, f"episode_{episode_id}.hdf5")
            with h5py.File(dataset_path, "r") as root:
                is_sim = root.attrs["sim"]
                original_action_shape = root["/action"].shape
                episode_len = original_action_shape[0]
                start_ts = np.random.choice(episode_len)
                qpos = root["/observations/qpos"][start_ts]
                image_dict = {
                    cam_name: root[f"/observations/images/{cam_name}"][start_ts]
                    for cam_name in self.camera_names
                }
                if is_sim:
                    action = root["/action"][start_ts:]
                    action_len = episode_len - start_ts
                else:
                    action = root["/action"][max(0, start_ts - 1) :]
                    action_len = episode_len - max(0, start_ts - 1)

            self.is_sim = is_sim
            padded_action = np.zeros(original_action_shape, dtype=np.float32)
            padded_action[:action_len] = action
            is_pad = np.zeros(episode_len)
            is_pad[action_len:] = 1

            all_cam_images = np.stack([image_dict[c] for c in self.camera_names], axis=0)
            image_data = torch.from_numpy(all_cam_images)
            qpos_data = torch.from_numpy(qpos).float()
            action_data = torch.from_numpy(padded_action).float()
            is_pad = torch.from_numpy(is_pad).bool()

            image_data = torch.einsum("k h w c -> k c h w", image_data) / 255.0
            action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
            qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]

            if self.speedup:
                lbl_ep = custom_labels[int(episode_id)]
                padded_labels = np.zeros(lbl_ep.shape, dtype=np.float32)
                lbl_slice = lbl_ep[start_ts:]
                padded_labels[: len(lbl_slice)] = lbl_slice
                label_data = torch.from_numpy(padded_labels).float()
                action_data, is_pad = act_utils.process_action_label(action_data, label_data, is_pad)

            return image_data, qpos_data, action_data, is_pad

    return CustomLabelEpisodicDataset


def main() -> None:
    dataset_dir_str = _pop_flag("--dataset_dir")
    label_npz_str = _pop_flag("--label_npz")
    label_key = _pop_flag("--label_key", "labels_budget_matched")

    if dataset_dir_str is None:
        sys.exit("--dataset_dir is required")

    dataset_dir = Path(dataset_dir_str).resolve()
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
    print(f"[train_bimanual_speedup] dataset_dir={dataset_dir} | num_episodes={n_eps}", flush=True)

    if label_npz_str is not None:
        label_npz = Path(label_npz_str).resolve()
        if not label_npz.exists():
            sys.exit(f"Label npz not found: {label_npz}")
        data = np.load(label_npz, allow_pickle=True)
        if label_key not in data:
            sys.exit(f"Key '{label_key}' not in {label_npz}. Available: {list(data.keys())}")
        raw_labels = data[label_key]
        if len(raw_labels) < n_eps:
            sys.exit(f"Label count {len(raw_labels)} < num_episodes {n_eps}")

        custom_labels: list[np.ndarray] = []
        prec_pcts, switch_rates = [], []
        for ep in range(n_eps):
            lbl = np.asarray(raw_labels[ep], dtype=np.int64)
            uniq = set(np.unique(lbl).tolist())
            if not uniq.issubset({0, 1}):
                sys.exit(f"Episode {ep} labels in {label_key} contain non-binary values: {sorted(uniq)}")
            with h5py.File(dataset_dir / f"episode_{ep}.hdf5", "r") as root:
                ep_len = int(root["/action"].shape[0])
            if len(lbl) != ep_len:
                sys.exit(f"Episode {ep} label len {len(lbl)} != action len {ep_len}")
            custom_labels.append(lbl)
            prec_pcts.append(float((lbl == 0).mean() * 100.0))
            switch_rates.append(float((lbl[1:] != lbl[:-1]).mean()) if len(lbl) > 1 else 0.0)

        print(
            f"[train_bimanual_speedup] custom labels: {label_npz} [{label_key}] | "
            f"precision={np.mean(prec_pcts):.1f}% | switch_rate={np.mean(switch_rates):.4f}",
            flush=True,
        )
        act_utils.EpisodicDataset = _make_custom_dataset_cls(custom_labels)
    else:
        print("[train_bimanual_speedup] using unmodified /labels from HDF5 (DemoSpeedup baseline)", flush=True)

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
