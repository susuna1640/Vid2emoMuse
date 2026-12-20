#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

# This launcher always starts fresh. A unique directory protects all previous
# experiments, including the checkpoint trained before the numerical fixes.
mkdir -p "$project_dir/checkpoints"
run_dir="$(mktemp -d "$project_dir/checkpoints/va_kd_retrain_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
printf 'New training directory: %s\n' "$run_dir"

bash "$project_dir/scripts/run_va_kd.sh" --epochs 20 --output-dir "$run_dir"

# Evaluation uses only the validation split and includes neutral and shuffled
# VA controls. Failure is propagated instead of reporting a partial run as done.
python "$project_dir/scripts/train_va_kd.py" \
  --evaluate-only --split val \
  --checkpoint "$run_dir/best.pt" --output-dir "$run_dir"

printf 'Training and validation diagnostics complete: %s\n' "$run_dir"
