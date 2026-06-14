#!/bin/bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <model_tag> <model_dir>"
  echo "Example: $0 qwen3_8b \$SCRATCH/models/qwen3-8b"
  exit 1
fi

MODEL_TAG="$1"
MODEL_DIR="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="$PROJECT_ROOT/results/$MODEL_TAG"

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Model directory does not exist: $MODEL_DIR" >&2
  exit 2
fi

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR" logs

echo "Submitting suite for $MODEL_TAG"
echo "MODEL_ID=$MODEL_DIR"
echo "OUTPUT_DIR=$OUTPUT_DIR"

jid1=$(sbatch --parsable --job-name="${MODEL_TAG}-quality" --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MODEL_ID="$MODEL_DIR",MODEL_TAG="$MODEL_TAG",OUTPUT_DIR="$OUTPUT_DIR" slurm/run_quality_efficiency.slurm)
jid2=$(sbatch --parsable --job-name="${MODEL_TAG}-behavior" --dependency=afterok:"$jid1" --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MODEL_ID="$MODEL_DIR",MODEL_TAG="$MODEL_TAG",OUTPUT_DIR="$OUTPUT_DIR" slurm/run_behavior_divergence.slurm)
jid3=$(sbatch --parsable --job-name="${MODEL_TAG}-leakage" --dependency=afterok:"$jid2" --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MODEL_ID="$MODEL_DIR",MODEL_TAG="$MODEL_TAG",OUTPUT_DIR="$OUTPUT_DIR" slurm/run_prompt_leakage.slurm)

echo "QUALITY_EFFICIENCY=$jid1"
echo "BEHAVIOR_DIVERGENCE=$jid2"
echo "PROMPT_LEAKAGE=$jid3"
squeue -j "$jid1","$jid2","$jid3"
