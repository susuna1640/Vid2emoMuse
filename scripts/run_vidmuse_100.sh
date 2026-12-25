#!/usr/bin/env bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse

OUT=outputs/baselines/vidmuse_100
mkdir -p "$OUT"

echo "=== [1/3] VidMuse 100-video generation on GPU 0 ==="
conda activate genmusic
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_vidmuse_100.py --output-dir "$OUT" || exit 1

echo "=== [2/3] EmoPredictor scoring for VidMuse ==="
CUDA_VISIBLE_DEVICES=0 python /home/lxm/EmoPredictor/evaluate.py \
  --audio_dir "${OUT}/wavs" --output_csv "${OUT}/emopred_vidmuse.csv" && \
python -u scripts/eval_wavdir_100.py \
  --stage score_emo --name vidmuse --wav-dir "${OUT}/wavs" --output-dir "$OUT" || exit 1

echo "=== [3/3] Offline CLAP & VGGish FAD for VidMuse ==="
conda activate eval
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/lxm/EMusic/models/huggingface
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_wavdir_100.py \
  --stage score_clap_fad --name vidmuse --wav-dir "${OUT}/wavs" --output-dir "$OUT" || exit 1

echo "=== [VidMuse DONE] ${OUT}/summary.json ==="
