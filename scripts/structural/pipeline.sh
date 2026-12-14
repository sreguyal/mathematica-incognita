#!/usr/bin/env bash
# Run from the repository root. This executes paid model calls after the dry run.
# Usage: bash scripts/structural/pipeline.sh THEORIES_JSON BANK EVALUATION [EVAL_CONFIG]
set -euo pipefail

theories="${1:?Supply a selected theory input file}"
bank="${2:?Supply a new bank output directory}"
evaluation="${3:?Supply a new evaluation output directory}"
config="${4:-configs/phases/structural-eval.yaml}"

uv run equational write-exams --input "$theories" --output "$bank"
uv run equational explore-eval --input "$bank" --config "$config" --dry-run
uv run equational explore-eval --input "$bank" --config "$config" --output "$evaluation" --watch
