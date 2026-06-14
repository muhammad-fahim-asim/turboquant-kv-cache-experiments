#!/bin/bash
#SBATCH --job-name=behavior-divergence
#SBATCH --account=IscrC_VisLLMs
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/behavior-divergence-%j.out
#SBATCH --error=logs/behavior-divergence-%j.err

set -euo pipefail

module load python/3.11.7
module load cuda/12.2

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/BDA-Project}"
cd "$PROJECT_ROOT"
mkdir -p logs

source "$SCRATCH/venvs/qwen/bin/activate"
export PYTHONUNBUFFERED=1
export MODEL_ID="${MODEL_ID:-$SCRATCH/models/qwen3-8b}"

python -m experiments.behavior_divergence
