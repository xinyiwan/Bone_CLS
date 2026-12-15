#!/bin/bash
#SBATCH --job-name=preprocess_2dslicer
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --time=01:00:00
#SBATCH --output=/projects/prjs1779/BONE-AI/logs/out/slurm-%x-%j.out
#SBATCH --error=/projects/prjs1779/BONE-AI/logs/err/slurm-%x-%j.err

# Input: the subset folder made by make_subset.py (images + masks only) and
# rsynced to the server. Only scans with a mask are processed.
# Override any variable with: sbatch --export=ALL,VAR=value jobs/preprocess.sh

set -euo pipefail

# ---------------------------------------------------------------- paths ----
PROJECT_ROOT=${PROJECT_ROOT:-/projects/prjs1779/BONE-AI}
REPO_ROOT=${REPO_ROOT:-${PROJECT_ROOT}/Bone_CLS}

SUBSET_NAME=${SUBSET_NAME:-waterfill-15pct}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/subset_data/${SUBSET_NAME}}

OUT_NAME=${OUT_NAME:-waterfill-15pct-mmsoft}
OUT_ROOT=${OUT_ROOT:-${PROJECT_ROOT}/output/preprocess/shape_256_${OUT_NAME}}
SEQUENCE_TABLE=${SEQUENCE_TABLE:-${DATA_ROOT}/case_metadata.csv}
CONFIG=${CONFIG:-${REPO_ROOT}/working/vision_model/preprocess/feature_config_v2.yaml}
LABELS_DIR=${LABELS_DIR:-${PROJECT_ROOT}/output/label_out/jsons}
CLINICAL_CSV=${CLINICAL_CSV:-${PROJECT_ROOT}/output/clinical_info/combined_clinical_info.csv}

# -------------------------------------------------------------- options ----
OUT_SIZE=${OUT_SIZE:-256}
SEQ_SUBJECT_COL=${SEQ_SUBJECT_COL:-case}   # subject column name in SEQUENCE_TABLE
# extra flags, override to e.g. EXTRA_ARGS="--overlay" for a real extraction run
EXTRA_ARGS=${EXTRA_ARGS:---overlay --save-mask --norm minmax_soft}

# ---------------------------------------------------------- environment ----
export UV_CACHE_DIR=${UV_CACHE_DIR:-${PROJECT_ROOT}/.uv-cache}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export MKL_NUM_THREADS=${OMP_NUM_THREADS}
export PYTHONUNBUFFERED=1

cd "${REPO_ROOT}"

echo "[$(date -Is)] host=$(hostname) job=${SLURM_JOB_ID:-local}"
echo "  DATA_ROOT      = ${DATA_ROOT}"
echo "  OUT_ROOT       = ${OUT_ROOT}"
echo "  SEQUENCE_TABLE = ${SEQUENCE_TABLE}"
echo "  SEQ_SUBJECT_COL= ${SEQ_SUBJECT_COL}"
echo "  CONFIG         = ${CONFIG}"
echo "  OUT_SIZE       = ${OUT_SIZE}"
echo "  EXTRA_ARGS     = ${EXTRA_ARGS}"
echo "  LABELS_DIR     = ${LABELS_DIR}"
echo "  CLINICAL_CSV   = ${CLINICAL_CSV}"

# ---------------------------------------------------------------- checks ----
# Fail early with a clear message instead of halfway through the run.
[ -d "${DATA_ROOT}" ]      || { echo "ERROR: DATA_ROOT not found: ${DATA_ROOT} (rsync the subset folder first)"; exit 1; }
[ -f "${SEQUENCE_TABLE}" ] || { echo "ERROR: SEQUENCE_TABLE not found: ${SEQUENCE_TABLE}"; exit 1; }
[ -f "${CONFIG}" ]         || { echo "ERROR: CONFIG not found: ${CONFIG}"; exit 1; }
n_masks=$(find "${DATA_ROOT}" -name "*_seg.nii*" | wc -l)
echo "  masks found    = ${n_masks}"
[ "${n_masks}" -gt 0 ]     || { echo "ERROR: no *_seg.nii* masks under ${DATA_ROOT}"; exit 1; }
mkdir -p "${OUT_ROOT}"

# ------------------------------------------------------------------ run ----
# shellcheck disable=SC2086
uv run python3 working/vision_model/preprocess/run.py \
    --data-root "${DATA_ROOT}" \
    --out-root "${OUT_ROOT}" \
    --sequence-table "${SEQUENCE_TABLE}" \
    --seq-subject-col "${SEQ_SUBJECT_COL}" \
    --config "${CONFIG}" \
    --out-size "${OUT_SIZE}" \
    --clinical-csv "${CLINICAL_CSV}" \
    ${EXTRA_ARGS}

echo "[$(date -Is)] done"
