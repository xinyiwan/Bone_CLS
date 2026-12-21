#!/bin/bash
# MedGemma 27B inference on the subset crops, with feature_prompts_v2.yaml
# (BTI-RADS feature set). Run AFTER jobs in working/vision_model/preprocess/jobs/preprocess.sh.
#
# Every run writes a record folder so the prompts can be checked later:
#   $RUN_DIR/config.yaml        copy of the prompt config used
#   $RUN_DIR/prompts/*.txt      exact system prompt per feature (dump_prompts.py)
#   $RUN_DIR/run_info.txt       git commit, metadata file, model, date
#   $RUN_DIR/results_per_image.csv   one row per image; column input_text = full prompt sent
#
# Submit (from anywhere):
#   sbatch working/vision_model/medgemma_pilot/jobs/run_medgemma_v2.sh
# Or after preprocess, with the job id of the preprocess run:
#   sbatch --dependency=afterok:<preprocess_job_id> working/vision_model/medgemma_pilot/jobs/run_medgemma_v2.sh
#
#SBATCH --job-name=medg-v2-r1
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --time=03:00:00
#SBATCH --output=/projects/prjs1779/BONE-AI/logs/out/slurm-%x-%j.out
#SBATCH --error=/projects/prjs1779/BONE-AI/logs/err/slurm-%x-%j.err

set -euo pipefail

export UV_CACHE_DIR=/projects/prjs1779/BONE-AI/.uv-cache
export HF_HOME=/scratch-shared/$USER/hf-cache

# Absolute paths: sbatch copies this script to a spool dir, so ${BASH_SOURCE[0]} is not the repo.
PROJECT_ROOT=${PROJECT_ROOT:-/projects/prjs1779/BONE-AI}
REPO=${REPO:-/gpfs/work2/0/prjs1779/BONE-AI/Bone_CLS}

SUBSET_NAME=${SUBSET_NAME:-waterfill-15pct-mmsoft}
MODEL=${MODEL:-/scratch-shared/$USER/models/medgemma-27b-it}
METADATA=${METADATA:-${PROJECT_ROOT}/output/preprocess/shape_512_${SUBSET_NAME}/metadata.csv}
CONFIG=${CONFIG:-feature_prompts_v2.yaml}
BATCH_SIZE=${BATCH_SIZE:-32}
# 1 = open question first (observation), then the label; 0 = label only (zero-shot). Zero-shot, single-slice, label mode only.
OBSERVE_FIRST=${OBSERVE_FIRST:-0}
OBS=()
[[ "$OBSERVE_FIRST" == "1" ]] && OBS=(--observe-first)

REPEATS=${REPEATS:-3}      # sampled repeats of every row (0 = none; main greedy run is always made)
TEMPERATURE=${TEMPERATURE:-0.7}   # sampling temperature for repeats (greedy is 0)
TOP_P=${TOP_P:-0.95}

RUN_DIR=${RUN_DIR:-/scratch-shared/$USER/BONE-AI/vlm_${SUBSET_NAME}_$(date +%Y%m%d_%H%M%S)}

export PYTHONUNBUFFERED=1
mkdir -p "$RUN_DIR"
cd "$REPO/working/vision_model/medgemma_pilot"

# Preflight: fail before the GPU is busy, not after.
[[ -f "$REPO/pyproject.toml" ]] || { echo "FATAL: no pyproject.toml under $REPO" >&2; exit 1; }
[[ -f "$METADATA" ]] || { echo "FATAL: metadata not found: $METADATA (run preprocess first)" >&2; exit 1; }
[[ -d "$MODEL" ]] || { echo "FATAL: model not found: $MODEL" >&2; exit 1; }
uv run --no-sync python -c "import torch, transformers" || {
    echo "FATAL: the venv is not importable (mid-install, or wrong project root)" >&2; exit 1; }

# ---- rows to score ------------------------------------------------------------
# Crops of other modalities may already be in the metadata (preprocess makes
# them for all features). Shape is read on T1W only, so drop the other shape rows here.
RUN_META=$RUN_DIR/metadata_run.csv
uv run --no-sync python - "$METADATA" "$RUN_META" <<'PY'
import sys
import pandas as pd

src, dst = sys.argv[1:]
df = pd.read_csv(src, dtype=str).fillna("")
keep = ~((df["feature_name"] == "shape") & (df["modality"] != "T1W"))
df[keep].to_csv(dst, index=False)
print(f"kept {int(keep.sum())}/{len(df)} rows (shape on T1W only)")
PY

# ---- record of this run -------------------------------------------------------
cp "$CONFIG" "$RUN_DIR/config.yaml"
uv run --no-sync python dump_prompts.py --config "$CONFIG" --out "$RUN_DIR/prompts"
{
    echo "date:      $(date -Is)"
    echo "host:      $(hostname) job=${SLURM_JOB_ID:-local}"
    echo "git:       $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git dirty: $(git -C "$REPO" status --porcelain 2>/dev/null | wc -l) changed file(s)"
    echo "config:    $CONFIG"
    echo "metadata:  $METADATA (scored: $RUN_META)"
    echo "model:     $MODEL"
    echo "rows:      $(($(wc -l < "$RUN_META") - 1))"
    echo "observe:   $OBSERVE_FIRST (1 = open question first)"
    echo "repeats:   $REPEATS (temperature $TEMPERATURE, top_p $TOP_P, seeds 1..$REPEATS)"
} > "$RUN_DIR/run_info.txt"
cat "$RUN_DIR/run_info.txt"

# ---- inference: one main greedy run (the record), then optional sampled repeats ----
# Main run: greedy, unchanged layout -> results.csv, results_per_image.csv, results_sanity.csv
uv run --no-sync python run_medgemma.py --mode infer \
    --model-id "$MODEL" \
    --metadata "$RUN_META" \
    --config "$CONFIG" \
    --batch-size "$BATCH_SIZE" \
    ${OBS[@]+"${OBS[@]}"} \
    --out "$RUN_DIR/results.csv"

# Per-image file for review_server.py, and a majority-vote per (case, feature).
uv run --no-sync python run_medgemma.py --mode combine \
    --inference-results "$RUN_DIR/results.csv" --out "$RUN_DIR/results_per_image.csv"
uv run --no-sync python run_medgemma.py --mode aggregate \
    --inference-results "$RUN_DIR/results.csv" --out "$RUN_DIR/results_sanity.csv"

# Repeats (REPEATS > 0): the same rows sampled REPEATS times, each with its own seed,
# in $RUN_DIR/repeats/. Compare them with analysis/repeat_agreement.py afterwards.
if (( REPEATS > 0 )); then
    mkdir -p "$RUN_DIR/repeats"
    for ((rep=1; rep<=REPEATS; rep++)); do
        uv run --no-sync python run_medgemma.py --mode infer \
            --model-id "$MODEL" \
            --metadata "$RUN_META" \
            --config "$CONFIG" \
            --batch-size "$BATCH_SIZE" \
            --temperature "$TEMPERATURE" --top-p "$TOP_P" --seed "$rep" \
            ${OBS[@]+"${OBS[@]}"} \
            --out "$RUN_DIR/repeats/rep$rep.csv"
        uv run --no-sync python run_medgemma.py --mode combine \
            --inference-results "$RUN_DIR/repeats/rep$rep.csv" \
            --out "$RUN_DIR/repeats/rep${rep}_per_image.csv"
    done
    # Agreement between the repeats (and with the greedy run). Needs at least 2 repeats.
    if (( REPEATS >= 2 )); then
        uv run --no-sync python ../analysis/repeat_agreement.py \
            --repeats "$RUN_DIR/repeats" --greedy "$RUN_DIR/results_per_image.csv" \
            --out "$RUN_DIR/repeat_agreement"
    fi
fi

# Unparsed answers show up as empty / PARSE_FAILED labels.
uv run --no-sync python - "$RUN_DIR/results_per_image.csv" <<'PY'
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1], dtype=str).fillna("")
bad = df["parsed_label"].isin(["", "PARSE_FAILED"])
print(f"per-image rows: {len(df)} | unparsed: {int(bad.sum())}")
if bad.any():
    print(df.loc[bad, "feature_name"].value_counts().to_string())
PY

echo "done -> $RUN_DIR"
echo "review with: python review_server.py --results $RUN_DIR/results_per_image.csv --port 8000"
