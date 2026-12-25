#!/usr/bin/env bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse

# Wait for abl5_joint_tok on GPU 0 to finish first so there is zero GPU contention
while [ ! -f outputs/ablations/abl5_joint_tok/summary.json ]; do
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for abl5_joint_tok on GPU 0 to finish..."
  sleep 30
done

OUT=outputs/baselines/filmcomposer_auto_va_100
mkdir -p "$OUT"
echo "=== [FilmComposer RC-MusicGen] 100-video eval on GPU 0 ==="
conda activate genmusic
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_filmcomposer_100.py \
  --stage generate --batch-size 8 --output-dir "$OUT" \
  --prompt-json data/va_cf/test_100_prompts/prompts_auto_va_100.json \
  --name filmcomposer_auto_va && \
CUDA_VISIBLE_DEVICES=0 python /home/lxm/EmoPredictor/evaluate.py \
  --audio_dir "${OUT}/wavs" --output_csv "${OUT}/emopred_filmcomposer_auto_va.csv" && \
python -u scripts/eval_filmcomposer_100.py \
  --stage score_emo --output-dir "$OUT" \
  --prompt-json data/va_cf/test_100_prompts/prompts_auto_va_100.json \
  --name filmcomposer_auto_va

conda activate eval
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/lxm/EMusic/models/huggingface
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_filmcomposer_100.py \
  --stage score_clap_fad --output-dir "$OUT" \
  --prompt-json data/va_cf/test_100_prompts/prompts_auto_va_100.json \
  --name filmcomposer_auto_va
echo "=== [FilmComposer DONE] ${OUT}/summary.json ==="
