"""Write the exact prompt each feature is asked with, for the record.

For every feature in the config it writes <out>/<feature>.system.txt: the
constant system message built by prompts.build_system_text (label mode, one
slice). The per-image user text is not in this file: it is the `input_text`
column of the results CSV, one value per image, and holds the full prompt sent.

Usage:
  python dump_prompts.py --config feature_prompts_v2.yaml --out <run folder>/prompts
"""
import argparse
from pathlib import Path

import yaml

import prompts

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--config", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

features = yaml.safe_load(a.config.read_text(encoding="utf-8"))["features"]
a.out.mkdir(parents=True, exist_ok=True)
for name, cfg in features.items():
    (a.out / f"{name}.system.txt").write_text(prompts.build_system_text(cfg) + "\n", encoding="utf-8")
print(f"{len(features)} system prompt(s) -> {a.out}")
