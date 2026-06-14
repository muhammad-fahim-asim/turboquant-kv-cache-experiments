#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <model_tag> <model_dir>"
  echo "Example: $0 tinyllama_1_1b \$SCRATCH/models/tinyllama-1.1b-chat-v1.0"
  exit 1
fi

"$PROJECT_ROOT/scripts/submit_model_suite.sh" "$1" "$2"
