#!/bin/bash
#SBATCH --job-name=formosan_mt_validate
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --export=ALL

set -euo pipefail

# --export=ALL carries the submitting shell's conda state into the job, which
# makes the activation below a no-op after module purge.
unset CONDA_SHLVL CONDA_PREFIX CONDA_PREFIX_1 CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER \
  CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module purge
module load miniconda
conda activate formosan_mt

EXP_DIR="${EXP_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PROJECT_DATA="${PROJECT_DATA:-${EXP_DIR}/data/corpora}"
TIER="${TIER:-in_domain_hard}"
TARGET_LANG="${TARGET_LANG:?TARGET_LANG is required}"
CORPUS_NAME="${CORPUS_NAME:?CORPUS_NAME is required}"

case "${TARGET_LANG}" in
  english) SHORT=en ;;
  chinese) SHORT=zh ;;
  *) echo "Unsupported TARGET_LANG=${TARGET_LANG}" >&2; exit 1 ;;
esac

INPUT="${INPUT:-${PROJECT_DATA}/${CORPUS_NAME}/big_corpus_${SHORT}_${TIER}.csv}"
OUTPUT_JSON="${OUTPUT_JSON:-${PROJECT_DATA}/${CORPUS_NAME}/provenance/validate_${SHORT}_${TIER}_runtime.json}"
PROFILE="${PROFILE:-${EXP_DIR}/configs/default_experiment.json}"
SPLIT_REPORT="${SPLIT_REPORT:-${PROJECT_DATA}/${CORPUS_NAME}/provenance/split_${SHORT}_${TIER}.json}"

SPLIT_REPORT_ARGS=()
if [[ -f "${SPLIT_REPORT}" ]]; then
  SPLIT_REPORT_ARGS=(--split-report "${SPLIT_REPORT}")
fi

srun --cpu-bind=cores python -u "${EXP_DIR}/scripts/validate_experiment.py" \
  --input "${INPUT}" \
  --profile "${PROFILE}" \
  --target-lang "${TARGET_LANG}" \
  "${SPLIT_REPORT_ARGS[@]}" \
  --output-json "${OUTPUT_JSON}"
