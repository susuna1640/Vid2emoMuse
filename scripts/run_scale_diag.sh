#!/usr/bin/env bash
set -euo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse
OUT=outputs/va_cf_scale_diag
mkdir -p "$OUT"

conda activate genmusic
echo "=== [1/3] Generate 100 video test songs for s0.15 & s0.30 (GPU 0, bs=4) ==="
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_scale_diag.py --stage generate --scales 0.15 0.30 --batch-size 4 --output-dir "$OUT"

echo "=== [2/3] EmoPredictor scoring ==="
for tag in s0.15 s0.30; do
  CUDA_VISIBLE_DEVICES=0 python /home/lxm/EmoPredictor/evaluate.py --audio_dir "$OUT/$tag" --output_csv "$OUT/emopred_${tag}.csv"
done
python -u scripts/eval_scale_diag.py --stage score_emo --scales 0.15 0.30 --output-dir "$OUT"

echo "=== [3/3] Offline CLAP & VGGish FAD scoring ==="
conda activate eval
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/lxm/EMusic/models/huggingface
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_scale_diag.py --stage score_clap_fad --scales 0.15 0.30 --output-dir "$OUT"
