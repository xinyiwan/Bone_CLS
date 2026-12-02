"""Build the 'Clinical CSV' for SlicerNNInteractive: one row per subject.
Demographics (birthdate, age, gender) from the old DICOM-based CSV; clinical fields
from the merged dataset's LLM1 `clinical_data` (has the manual fixes). First study per subject.
Usage: slicer_clinical_csv.py <merged.csv> <old_clinical.csv> <out.csv> [subset.csv]"""
import ast, sys
import pandas as pd

merged, old, out, *sub = sys.argv[1:]
d = pd.read_csv(merged, low_memory=False)
if sub:
    d = d[d.subject_code.isin(pd.read_csv(sub[0]).subject_code)]
MAP = {"symptoms": "Patient Symptoms", "history_of_neoplasm": "History of neoplasm",
       "suspected_metastasis": "Suspected metastatic disease",
       "skeletal_location": "Skeletal Location", "location_within_bone": "Location within bone"}
rows = []
for sc, g in d.drop_duplicates("subject_code").groupby("subject_code"):
    cd = ast.literal_eval(g.clinical_data.iloc[0]) if isinstance(g.clinical_data.iloc[0], str) else {}
    rows.append({"subject": sc, **{k: cd.get(v, "") for k, v in MAP.items()}})
new = pd.DataFrame(rows)
demo = pd.read_csv(old).drop_duplicates("subject")[["subject", "birthdate", "age", "gender"]]
res = demo.merge(new, on="subject", how="inner")
res.to_csv(out, index=False)
print(f"{len(res)} subjects -> {out}; missing demographics: {len(new) - len(res)}")
