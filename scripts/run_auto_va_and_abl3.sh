#!/usr/bin/env bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse

# Part 1: Vid2EmoMuse (Auto V-A) 100-video evaluation on GPU 1 (~10-15 min)
OUT_AUTO=outputs/va_v3_auto_va_100
mkdir -p "$OUT_AUTO"
if [ ! -f "${OUT_AUTO}/summary.json" ]; then
  echo "=== [PART 1] Vid2EmoMuse (Auto V-A) 100-video eval on GPU 1 ==="
  conda activate genmusic
  CUDA_VISIBLE_DEVICES=1 python -u scripts/eval_v3_auto_va.py --stage generate --batch-size 8 --output-dir "$OUT_AUTO" && \
  CUDA_VISIBLE_DEVICES=1 python /home/lxm/EmoPredictor/evaluate.py --audio_dir "${OUT_AUTO}/wavs" --output_csv "${OUT_AUTO}/emopred_v3_auto_va.csv" && \
  python -u scripts/eval_v3_auto_va.py --stage score_emo --output-dir "$OUT_AUTO"
  conda activate eval
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/lxm/EMusic/models/huggingface
  CUDA_VISIBLE_DEVICES=1 python -u scripts/eval_v3_auto_va.py --stage score_clap_fad --output-dir "$OUT_AUTO"
fi

# Part 2: Re-run abl3_no_rhythm with proper null-chroma (zeroed self_wav) on GPU 1
echo "=== [PART 2] Clean abl3_no_rhythm (null-chroma) on GPU 1 ==="
sed 's/nvidia-smi --query-gpu=index,memory.free/nvidia-smi -i 1 --query-gpu=index,memory.free/' scripts/run_v3_ablations.sh > scripts/run_v3_ablations_gpu1.sh
chmod +x scripts/run_v3_ablations_gpu1.sh
bash scripts/run_v3_ablations_gpu1.sh abl3_no_rhythm
