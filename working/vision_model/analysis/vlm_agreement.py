"""
VLM agreement checks, without ground truth.

1. Within-subject agreement: for each subject and feature, how often the VLM gives the
   same label on its different images (planes / slices).
2. VLM vs LLM (report) agreement on the BTI-linked features, using the LLM BTI values
   from the merged dataset as a pseudo ground truth.

Per subject and feature, one decision from the per-image labels:
  - 1 image                      -> single (no agreement check possible)
  - all images agree             -> confident, that label
  - 2 images disagree            -> uncertain
  - 3+ images, strict majority   -> majority label (confident only if unanimous)
  - 3+ images, no strict majority-> uncertain

Usage:
  python vlm_agreement.py --results <run>/results_per_image.csv \
      --merged output/merged_data/kira-1104-combined_dataset.filtered.csv \
      --subset-csv output/subset/subset_waterfill_filtered1106-15pct.csv \
      --review <BTRecordsLLM>/output/subset_pct15/subset_review.json \
      --out-dir <run>/agreement
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

# BTI-linked VLM features and the LLM field each one is compared with.
BTI_FEATURES = ["shape", "fibrous_component", "fluid_hemorrhage", "soft_tissue_invasion",
                "T1W_FS_CE_pattern"]
BAD = {"", "PARSE_FAILED", "Not specified", "nan", "None"}


def decide(labels: list[str]) -> tuple[str, str]:
    """(decision, status) from the per-image labels of one subject and feature."""
    n = len(labels)
    c = Counter(labels)
    top_label, top_n = c.most_common(1)[0]
    if n == 1:
        return top_label, "single"
    if top_n == n:
        return top_label, "confident"
    if n == 2:
        return "", "uncertain"
    if top_n > n / 2:
        return top_label, "majority"
    return "", "uncertain"


def within_subject(res: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (case, feat), g in res.groupby(["case_id", "feature_name"]):
        labels = g["parsed_label"].tolist()
        dec, status = decide(labels)
        pairs = [(a, b) for i, a in enumerate(labels) for b in labels[i + 1:]]
        agree = sum(a == b for a, b in pairs) / len(pairs) if pairs else float("nan")
        rows.append({"case_id": case, "feature_name": feat, "n_images": len(labels),
                     "labels": ";".join(labels), "decision": dec, "status": status,
                     "pairwise_agreement": agree})
    dec_df = pd.DataFrame(rows)

    summary = []
    for feat, g in dec_df.groupby("feature_name"):
        multi = g[g.n_images >= 2]
        summary.append({
            "feature_name": feat,
            "subjects": len(g),
            "multi_image_subjects": len(multi),
            "mean_pairwise_agreement": round(multi.pairwise_agreement.mean(), 3),
            "unanimous": round((multi.status == "confident").mean(), 3) if len(multi) else None,
            "uncertain": round((g.status == "uncertain").mean(), 3),
        })
    return dec_df, pd.DataFrame(summary).sort_values("mean_pairwise_agreement")


def answer_distribution(res: pd.DataFrame, dec: pd.DataFrame) -> pd.DataFrame:
    """How often each label is given, per feature: over images, and over subject decisions
    (confident / majority only, so uncertain subjects are not counted as an answer)."""
    img = res.groupby(["feature_name", "parsed_label"]).size().rename("n_images")
    img_pct = img / img.groupby(level=0).transform("sum")
    d = dec[dec.status.isin(["confident", "majority", "single"])]
    subj = d.groupby(["feature_name", "decision"]).size().rename("n_subjects")
    subj_pct = subj / subj.groupby(level=0).transform("sum")
    out = pd.concat([img, img_pct.rename("pct_images"), subj, subj_pct.rename("pct_subjects")], axis=1)
    out.index.names = ["feature_name", "label"]
    return out.fillna(0).reset_index().sort_values(["feature_name", "n_images"], ascending=[True, False])


def llm_bti_values(merged_path: Path, subset_csv: Path, review_path: Path | None) -> pd.DataFrame:
    """One LLM value per subject for each BTI-linked field (missing or conflicting -> blank)."""
    fix: dict[str, dict] = {}
    if review_path and review_path.exists():
        for v in json.load(open(review_path)).values():
            fx = {f: x["corrected_value"] for f, x in v["fields"].items()
                  if x["verdict"] == "incorrect" and x["corrected_value"] is not None}
            if fx:
                fix[str(v["info_key"])] = fx

    m = pd.read_csv(merged_path, dtype={"info_key": str}, low_memory=False)
    subset = pd.read_csv(subset_csv, dtype=str)["subject_code"].str.strip()
    m = m[m.subject_code.isin(subset)]

    per_study = []
    for r in m.itertuples():
        c = ast.literal_eval(r.clinical_data)
        i = ast.literal_eval(r.imaging_features)
        i.update(fix.get(str(r.info_key), {}))
        ce = str(c.get("MRI contrast enhancement", "")).strip()
        per_study.append({
            "subject_code": r.subject_code,
            "shape": str(i.get("Shape", "")).strip(),
            "fibrous_component": str(i.get("Fibrous Component", "")).strip(),
            "fluid_hemorrhage": str(i.get("Fluid/Hemorrhage", "")).strip(),
            "soft_tissue_invasion": str(i.get("Soft Tissue Invasion", "")).strip(),
            "contrast_llm": ce,
        })
    df = pd.DataFrame(per_study)

    def one(vals: pd.Series) -> str:
        vals = {v for v in vals if v not in BAD and v.lower() != "absence/unknown"}
        return vals.pop() if len(vals) == 1 else ""   # conflicting studies -> blank

    out = df.groupby("subject_code").agg(lambda s: one(s)).reset_index()
    # contrast: LLM 'No enhancement' -> absence; any other enhancement -> present; else blank
    def contrast(v: str) -> str:
        if v.lower() == "no enhancement":
            return "No enhancement"
        if "enhancement" in v.lower() and v:
            return "enhancement"
        return ""
    out["T1W_FS_CE_pattern"] = out.pop("contrast_llm").map(contrast)
    return out


def vlm_llm_pairs(dec: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    """Subject-level pairs (VLM decision, LLM value) for BTI-linked features."""
    rows = []
    vlm = dec[dec.feature_name.isin(BTI_FEATURES)]
    for r in vlm.itertuples():
        if r.feature_name == "T1W_FS_CE_pattern":
            # VLM label -> enhancement vs none, to match LLM 'No enhancement' / 'enhancement'
            vlm_val = "No enhancement" if r.decision == "No enhancement" else "enhancement" if r.decision else ""
        else:
            vlm_val = r.decision
        llm_row = llm.loc[llm.subject_code == r.case_id, r.feature_name]
        llm_val = llm_row.iloc[0] if len(llm_row) else ""
        rows.append({"subject_code": r.case_id, "feature_name": r.feature_name,
                     "vlm_status": r.status, "vlm": vlm_val, "llm": llm_val})
    return pd.DataFrame(rows)


def report_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for feat, g in pairs.groupby("feature_name"):
        usable = g[(g.vlm != "") & (g.llm != "")]
        conf = usable[usable.vlm_status.isin(["confident", "majority", "single"])]
        agree = (conf.vlm == conf.llm).mean() if len(conf) else float("nan")
        kappa = (cohen_kappa_score(conf.vlm, conf.llm)
                 if len(conf) and conf.vlm.nunique() + conf.llm.nunique() > 2 else float("nan"))
        out.append({"feature_name": feat, "subjects_both": len(g), "usable": len(usable),
                    "usable_confident": len(conf), "agreement_confident": round(agree, 3),
                    "kappa_confident": round(kappa, 3) if kappa == kappa else None,
                    "vlm_uncertain_or_blank": int((g.vlm == "").sum())})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--subset-csv", type=Path, required=True)
    ap.add_argument("--review", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    res = pd.read_csv(args.results, dtype=str).fillna("")
    res = res[~res.parsed_label.isin(BAD)]

    dec, intra = within_subject(res)
    print("== 1. Within-subject agreement (VLM, same subject and feature) ==")
    print(intra.to_string(index=False))

    dist = answer_distribution(res, dec)
    print("\n== 0. Distribution of VLM answers ==")
    print(dist.round(3).to_string(index=False))

    llm = llm_bti_values(args.merged, args.subset_csv, args.review)
    pairs = vlm_llm_pairs(dec, llm)
    cmp_ = report_pairs(pairs)
    print("\n== 2. VLM vs LLM on BTI-linked features (LLM as pseudo ground truth) ==")
    print(cmp_.to_string(index=False))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dec.to_csv(args.out_dir / "subject_feature_decisions.csv", index=False)
    dist.round(3).to_csv(args.out_dir / "vlm_answer_distribution.csv", index=False)
    intra.to_csv(args.out_dir / "within_subject_agreement.csv", index=False)
    pairs.to_csv(args.out_dir / "vlm_vs_llm_pairs.csv", index=False)
    cmp_.to_csv(args.out_dir / "vlm_vs_llm_agreement.csv", index=False)
    print(f"\n-> {args.out_dir}")


if __name__ == "__main__":
    main()
