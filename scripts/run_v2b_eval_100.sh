#!/usr/bin/env bash
set -euo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse
OUT=outputs/va_cf_v2_eval_100
rm -rf "$OUT"
mkdir -p "$OUT"

conda activate genmusic
echo "=== [1/3] Generate 100 video test songs for V2-B best.pt (GPU 0, bs=8) ==="
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_scale_diag.py --stage generate --config configs/va_cf_v2.json --checkpoint checkpoints/va_cf_v2/best.pt --scales 1.0 --batch-size 8 --output-dir "$OUT"

echo "=== [2/3] EmoPredictor scoring ==="
CUDA_VISIBLE_DEVICES=0 python /home/lxm/EmoPredictor/evaluate.py --audio_dir "$OUT/s1.00" --output_csv "$OUT/emopred_s1.00.csv"
python -u scripts/eval_scale_diag.py --stage score_emo --config configs/va_cf_v2.json --scales 1.0 --output-dir "$OUT"

echo "=== [3/3] Offline CLAP & VGGish FAD scoring ==="
conda activate eval
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/lxm/EMusic/models/huggingface
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_scale_diag.py --stage score_clap_fad --config configs/va_cf_v2.json --scales 1.0 --output-dir "$OUT"
