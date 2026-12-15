#!/usr/bin/env python3
"""Export kinematic labels (lead 0 / lead 40) to an npz for train_bimanual_speedup.py --label_npz.

Read-only on HDF5; uses the same defaults as third_party/kin_seg/run_label_kin.py.

  python scripts/export_kin_labels_npz.py --dataset_dir data/sim_insertion_human \
      --out data/outputs/course_3seed/kin_labels_50ep.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party"))

from kin_seg.features import extract_features  # noqa: E402
from kin_seg.segment import segment_episode  # noqa: E402

LEADS = (0, 40)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", default=str(ROOT / "data/sim_insertion_human"))
    ap.add_argument("--out", default=str(ROOT / "data/outputs/course_3seed/kin_labels_50ep.npz"))
    args = ap.parse_args()

    paths = sorted(Path(args.dataset_dir).glob("episode_*.hdf5"), key=lambda p: int(p.stem.split("_")[1]))
    out = {f"labels_kin_lead{n}": [] for n in LEADS}
    for p in paths:
        with h5py.File(p, "r") as root:
            qpos = root["/observations/qpos"][()]
        feats = extract_features(qpos, win=5)
        for n in LEADS:
            lbl = segment_episode(
                feats["X"], feats["gripper_dg"], method="gmm", seed=0, dg_thresh=0.025,
                gripper_half_window=6, hysteresis_n=5, macro=feats.get("macro"),
                early_frac=0.14, speed_percentile=70.0, precision_lead_frames=n,
            )
            out[f"labels_kin_lead{n}"].append(np.asarray(lbl, dtype=np.int64))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **{k: np.stack(v) for k, v in out.items()})
    for k, v in out.items():
        print(f"{k}: {len(v)} eps | precision={np.mean([(x == 0).mean() for x in v]) * 100:.1f}%")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
