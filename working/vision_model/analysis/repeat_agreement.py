"""Agreement between repeated (sampled) inference runs on the same images.

Input: the repeat files written by jobs/run_medgemma_v2.sh, i.e. a folder with
rep<k>_per_image.csv files (one row per image, column parsed_label). Optionally the
main greedy results_per_image.csv, to see how often the sampled majority matches it.

An image is identified by (case_id, feature_name, image_path). For each image:
  - labels: the answer of every repeat (PARSE_FAILED / blank counted as unparsed)
  - unanimous: all parsed answers are the same
  - modal: most common answer (ties -> the one seen first)
  - pairwise: share of repeat pairs that agree (1.0 when all agree)
Per feature: number of images, share unanimous, mean pairwise agreement, and
(if --greedy is given) share of images where the modal sampled answer equals the greedy one.

Outputs in --out: per_image.csv and per_feature.csv.

  python repeat_agreement.py --repeats <run>/repeats --greedy <run>/results_per_image.csv --out <run>/repeat_agreement
"""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

KEY = ["case_id", "feature_name", "image_path"]


def load_repeats(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("rep*_per_image.csv"), key=lambda p: int(p.name[3:].split("_")[0]))
    if len(files) < 2:
        raise SystemExit(f"need at least 2 repeat files in {folder}, found {len(files)}")
    parts = []
    for f in files:
        df = pd.read_csv(f, dtype=str).fillna("")
        df["repeat"] = f.name.split("_")[0][3:]
        parts.append(df[KEY + ["parsed_label", "repeat"]])
    return pd.concat(parts, ignore_index=True)


def summarise_image(labels: list[str]) -> dict:
    valid = [x for x in labels if x not in ("", "PARSE_FAILED")]
    c = Counter(valid)
    modal, modal_n = (c.most_common(1)[0] if c else ("", 0))
    pairs = list(combinations(valid, 2))
    pairwise = (sum(a == b for a, b in pairs) / len(pairs)) if pairs else float("nan")
    return {
        "n_repeats": len(labels),
        "n_parsed": len(valid),
        "labels": ";".join(labels),
        "unanimous": bool(valid) and len(c) == 1 and len(valid) == len(labels),
        "modal": modal,
        "modal_share": (modal_n / len(valid)) if valid else float("nan"),
        "pairwise": pairwise,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeats", type=Path, required=True, help="folder with rep<k>_per_image.csv files")
    ap.add_argument("--greedy", type=Path, help="main greedy results_per_image.csv (optional reference)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rep = load_repeats(a.repeats)
    rows = []
    for key, g in rep.sort_values("repeat").groupby(KEY, sort=False):
        rows.append({**dict(zip(KEY, key)), **summarise_image(list(g["parsed_label"]))})
    per_image = pd.DataFrame(rows)

    if a.greedy:
        gr = pd.read_csv(a.greedy, dtype=str).fillna("")
        gr = gr.drop_duplicates(KEY).set_index(KEY)["parsed_label"]
        per_image["greedy"] = [gr.get(tuple(r), "") for r in per_image[KEY].itertuples(index=False)]
        per_image["modal_matches_greedy"] = per_image["modal"] == per_image["greedy"]

    per_feature = per_image.groupby("feature_name").agg(
        n_images=("unanimous", "size"),
        share_unanimous=("unanimous", "mean"),
        mean_pairwise=("pairwise", "mean"),
        mean_modal_share=("modal_share", "mean"),
    )
    if a.greedy:
        per_feature["share_modal_matches_greedy"] = per_image.groupby("feature_name")["modal_matches_greedy"].mean()
    per_feature = per_feature.round(3)

    a.out.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(a.out / "per_image.csv", index=False)
    per_feature.to_csv(a.out / "per_feature.csv")
    n_rep = rep["repeat"].nunique()
    print(f"{n_rep} repeats, {len(per_image)} images -> {a.out}")
    print(per_feature.to_string())


if __name__ == "__main__":
    main()
