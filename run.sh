#!/usr/bin/env bash
set -euo pipefail

# Generic runner for vllm#73184 Phase 3 (L4) PoC scripts.
# Usage:
#   MODEL_ROOT=/path/to/models ./run.sh <script.py> [args...]
# Example:
#   MODEL_ROOT=/models ./run.sh e1_redo.py
#   MODEL_ROOT=/models ./run.sh e9_tp2_fixed.py qwen3_4b_tp2
#   MODEL_ROOT=/models ./run.sh e10_hybrid_eagle_parity.py eagle3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_ROOT="${MODEL_ROOT:-/models}"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-1}"

mkdir -p "${SCRIPT_DIR}/results"
cd "${SCRIPT_DIR}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <script.py> [args...]" >&2
  exit 1
fi

exec python3 "$@"
