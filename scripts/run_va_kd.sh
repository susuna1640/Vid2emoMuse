#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

# Run after `conda activate genmusic`. Remaining arguments go to the trainer.
python scripts/prepare_va_data.py --config configs/va_kd.json
torchrun --standalone --nproc_per_node=2 scripts/train_va_kd.py --config configs/va_kd.json "$@"
