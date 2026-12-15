"""
Max diameter of the lesion from its segmentation, in mm, measured as the
report does: the longest of the three axis lengths (AxBxC mm, take the largest).

For every segmentation found by pairs.find_pairs (reviewed mask preferred over
history, same as run.py), take the length of the lesion along each axis and
keep the longest. Then give each subject one value (median over its masks).

Outputs (in --out-dir):
  max_diameter_subject.csv  one row per subject: median_diameter_mm (use this),
                            max_diameter_mm, n_masks
  max_diameter_masks.csv    one row per mask, for checking

Usage:
  python max_diameter.py --data-root /Volumes/SanDisk/BONE-AI/tmp_sorted_data \
      --subset-csv output/subset/subset_waterfill_filtered1106-15pct.csv \
      --out-dir output/BTI/max_diameter
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairs import find_pairs  # noqa: E402


def axis_extents_mm(mask: np.ndarray, zooms) -> np.ndarray:
    """Length of the lesion's bounding box along each of the three axes, in mm
    (voxel count along the axis times voxel spacing)."""
    idx = np.argwhere(mask)
    span = idx.max(axis=0) - idx.min(axis=0) + 1
    return span * np.asarray(zooms[:3], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--subset-csv", type=Path, help="optional: subject_code column to restrict to")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    subjects = None
    if args.subset_csv:
        subjects = pd.read_csv(args.subset_csv, dtype=str)["subject_code"].str.strip().tolist()

    rows = []
    for subject, session, scan, image_path, seg_path, source in find_pairs(args.data_root, subjects):
        if image_path is None:
            continue
        mask_img = nib.load(str(seg_path))
        mask = np.asanyarray(mask_img.dataobj) > 0
        if not mask.any():
            print(f"[WARN] empty mask: {seg_path}")
            continue
        zooms = nib.load(str(image_path)).header.get_zooms()[:3]
        ext = axis_extents_mm(mask, zooms)
        d = float(ext.max())
        rows.append({"subject_code": subject, "session": session, "scan": scan,
                     "source": source, "voxels": int(mask.sum()),
                     "ext_1_mm": round(ext[0], 2), "ext_2_mm": round(ext[1], 2),
                     "ext_3_mm": round(ext[2], 2), "max_diameter_mm": round(d, 2)})
        print(f"{subject}/{session}/{scan} ({source}): {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} -> {d:.1f} mm")

    if not rows:
        raise SystemExit("no masks found -- check --data-root / --subset-csv")

    masks = pd.DataFrame(rows)
    g = masks.groupby("subject_code")["max_diameter_mm"]
    subj = pd.DataFrame({
        "median_diameter_mm": g.median().round(2),   # one value per subject: use this
        "max_diameter_mm": g.max().round(2),
        "n_masks": g.size(),
    }).reset_index()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    masks.to_csv(args.out_dir / "max_diameter_masks.csv", index=False)
    subj.to_csv(args.out_dir / "max_diameter_subject.csv", index=False)
    print(f"\n{len(subj)} subject(s), {len(masks)} mask(s) -> {args.out_dir}")


if __name__ == "__main__":
    main()
