"""
Build the sequence table that run.py needs (--sequence-table), from the reviewed
classifier output (clf_perf/.../combined_reviewed.csv).

Output columns: case, session, scan, sequence
  case     = subject code (BONE_AI_xxx)      -> run.py --seq-subject-col case
  session  = study folder (Estudio)
  scan     = series folder (Serie)
  sequence = composite label from the reviewed W / FS / C finals (e.g. T1W_FS_CE)

Scans missing from the reviewed table are not written; run.py then skips them.

Usage:
  python make_sequence_table.py \\
      --reviewed clf_perf/batch_1_5/combined_reviewed.csv \\
      --subset-csv output/subset/subset_waterfill_filtered1106-15pct.csv \\
      --out <subset folder>/case_metadata.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Same composite rule that seg_model/pairs.py uses, so labels match the rest of the project.
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "working" / "seg_model"))
from pairs import _composite_sequence  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reviewed", type=Path, required=True, help="combined_reviewed.csv")
    ap.add_argument("--subset-csv", type=Path, help="optional: keep only subject_code in this CSV")
    ap.add_argument("--out", type=Path, required=True, help="output case_metadata.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.reviewed, dtype=str, low_memory=False).fillna("")
    df["case"] = df["Paciente"].str.strip()
    df["session"] = df["Estudio"].str.strip()
    df["scan"] = df["Serie"].str.strip()
    if args.subset_csv:
        keep = pd.read_csv(args.subset_csv, dtype=str)["subject_code"].str.strip()
        df = df[df["case"].isin(keep)]

    df["sequence"] = [
        _composite_sequence(w, fs, c)
        for w, fs, c in zip(df["Clase W Final"], df["Clase FS Final"], df["Clase C Final"])
    ]
    df = df[df["sequence"] != "unknown"]

    # Same scan can appear twice in the reviewed table. Keep one; warn if the labels disagree.
    key = ["case", "session", "scan"]
    conflicts = df.groupby(key)["sequence"].nunique()
    n_conf = int((conflicts > 1).sum())
    if n_conf:
        print(f"WARNING: {n_conf} scan(s) have conflicting sequence labels; keeping the first")
    out = df.drop_duplicates(key, keep="first")[key + ["sequence"]]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} scans, {out['case'].nunique()} subjects -> {args.out}")


if __name__ == "__main__":
    main()
