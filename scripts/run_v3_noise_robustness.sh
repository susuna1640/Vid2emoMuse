#!/usr/bin/env bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse

OUT=outputs/v3_noise_robustness
mkdir -p "$OUT"

MIN_FREE_MB=14000

pick_gpu() {
  local stable=0
  local last_idx=""
  while true; do
    local best idx free
    best=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -k2 -nr | head -n1)
    idx=$(echo "$best" | cut -d, -f1 | tr -d " ")
    free=$(echo "$best" | cut -d, -f2 | tr -d " ")
    if [ "$free" -ge "$MIN_FREE_MB" ]; then
      if [ "$idx" = "$last_idx" ]; then
        stable=$((stable + 1))
      else
        stable=1
        last_idx="$idx"
      fi
      if [ "$stable" -ge 2 ]; then
        GPU_ID="$idx"
        GPU_FREE="$free"
        echo "[$(date '+%H:%M:%S')] GPU $GPU_ID stably has ${GPU_FREE} MiB free -> launching!"
        return 0
      fi
      sleep 10
    else
      stable=0
      last_idx=""
      echo "[$(date '+%H:%M:%S')] Waiting for GPU (>= ${MIN_FREE_MB} MiB free); best is GPU ${idx} (${free} MiB)..."
      sleep 30
    fi
  done
}

# 1. Generate sigma=0.1, 0.2, 0.3 (resumable per song)
conda activate genmusic
while true; do
  pick_gpu
  BS=4
  if [ "$GPU_FREE" -ge 28000 ]; then
    BS=8
  fi
  echo "=== [1/4] Generating sigma=0.1, 0.2, 0.3 (GPU=$GPU_ID, bs=$BS) ==="
  if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_v3_noise_robustness.py \
       --stage generate --batch-size "$BS" --output-dir "$OUT"; then
    break
  fi
  echo "[$(date '+%H:%M:%S')] Interrupted (likely contention), retrying in 30s..."
  sleep 30
done

# 2. EmoPredictor scoring
while true; do
  pick_gpu
  echo "=== [2/4] EmoPredictor scoring (GPU=$GPU_ID) ==="
  if CUDA_VISIBLE_DEVICES=$GPU_ID python /home/lxm/EmoPredictor/evaluate.py --audio_dir "${OUT}/sigma_0p1/wavs" --output_csv "${OUT}/sigma_0p1/emopred_sigma_0p1.csv" && \
     CUDA_VISIBLE_DEVICES=$GPU_ID python /home/lxm/EmoPredictor/evaluate.py --audio_dir "${OUT}/sigma_0p2/wavs" --output_csv "${OUT}/sigma_0p2/emopred_sigma_0p2.csv" && \
     CUDA_VISIBLE_DEVICES=$GPU_ID python /home/lxm/EmoPredictor/evaluate.py --audio_dir "${OUT}/sigma_0p3/wavs" --output_csv "${OUT}/sigma_0p3/emopred_sigma_0p3.csv" && \
     python -u scripts/eval_v3_noise_robustness.py --stage score_emo --output-dir "$OUT"; then
    break
  fi
  sleep 30
done

# 3. ImageBind scoring (fast ~30s total using cached video embeddings!)
while true; do
  pick_gpu
  echo "=== [3/4] ImageBind scoring (GPU=$GPU_ID) ==="
  if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_imagebind_100.py \
       --output-json "${OUT}/imagebind_all.json" \
       --targets \
         sigma_0p0=/home/lxm/Vid2emoMuse/outputs/va_v3_eval_100/v3 \
         sigma_0p1=/home/lxm/Vid2emoMuse/${OUT}/sigma_0p1/wavs \
         sigma_0p2=/home/lxm/Vid2emoMuse/${OUT}/sigma_0p2/wavs \
         sigma_0p3=/home/lxm/Vid2emoMuse/${OUT}/sigma_0p3/wavs; then
    break
  fi
  sleep 30
done

# 4. Offline CLAP & VGGish FAD
conda activate eval
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/lxm/EMusic/models/huggingface
while true; do
  pick_gpu
  echo "=== [4/4] Offline CLAP & FAD scoring (GPU=$GPU_ID) ==="
  if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_v3_noise_robustness.py --stage score_clap_fad --output-dir "$OUT"; then
    break
  fi
  sleep 30
done

echo "=== V-A NOISE ROBUSTNESS COMPLETE: ${OUT}/summary.json ==="
