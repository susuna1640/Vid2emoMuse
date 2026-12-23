#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-0}"
OUT_DIR="${2:-outputs/va_cf_test_eval}"
LIMIT="${3:-0}"
BATCH_SIZE="${4:-8}"

cd /home/lxm/Vid2emoMuse
source /root/miniconda3/etc/profile.d/conda.sh

echo "=== [1/3] Batched Generation (GPU=$GPU_ID, limit=$LIMIT, bs=$BATCH_SIZE) ==="
conda activate genmusic
CUDA_VISIBLE_DEVICES="$GPU_ID" python -u scripts/generate_test_batch.py \
  --config configs/va_cf.json \
  --checkpoint checkpoints/va_cf/best.pt \
  --split test \
  --modes student neutral \
  --batch-size "$BATCH_SIZE" \
  --duration 15.0 \
  --limit "$LIMIT" \
  --output-dir "$OUT_DIR"

echo "=== [2/3] EmoPredictor V/A Scoring (genmusic env) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" python -u scripts/score_test_eval.py \
  --stage emopred \
  --config configs/va_cf.json \
  --split test \
  --eval-dir "$OUT_DIR" \
  --limit "$LIMIT"

echo "=== [3/3] CLAP + VGGish FAD Scoring (eval env) ==="
conda activate eval
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/lxm/EMusic/models/huggingface
CUDA_VISIBLE_DEVICES="$GPU_ID" python -u scripts/score_test_eval.py \
  --stage clap_fad \
  --config configs/va_cf.json \
  --split test \
  --eval-dir "$OUT_DIR" \
  --limit "$LIMIT"

echo "=== FULL TEST EVALUATION FINISHED: $OUT_DIR/summary_report.json ==="
