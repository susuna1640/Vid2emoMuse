#!/usr/bin/env bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse
OUT=outputs/va_v3_eval_100
mkdir -p "$OUT"

MIN_FREE_MB=15000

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
        echo "[$(date "+%Y-%m-%d %H:%M:%S")] GPU $GPU_ID stably has ${GPU_FREE} MiB free -> launching!"
        return 0
      fi
      echo "[$(date "+%Y-%m-%d %H:%M:%S")] GPU $idx has ${free} MiB free (confirming stability 1/2)..."
      sleep 15
    else
      stable=0
      last_idx=""
      echo "[$(date "+%Y-%m-%d %H:%M:%S")] Waiting for GPU (>= ${MIN_FREE_MB} MiB free); best is GPU ${idx} (${free} MiB free)..."
      sleep 30
    fi
  done
}

# Stage 1: Resumable generation with auto-retry on OOM
conda activate genmusic
while true; do
  pick_gpu
  BS=4
  if [ "$GPU_FREE" -ge 30000 ]; then
    BS=8
  fi
  echo "=== [1/3] Generate 100 video test songs for V3 best.pt (GPU=$GPU_ID, bs=$BS) ==="
  if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_v3_100.py --stage generate --batch-size "$BS" --output-dir "$OUT"; then
    break
  fi
  echo "[$(date "+%Y-%m-%d %H:%M:%S")] Generation interrupted (likely OOM/contention), retrying after 30s..."
  sleep 30
done

# Stage 2: EmoPredictor
while true; do
  pick_gpu
  echo "=== [2/3] EmoPredictor scoring (GPU=$GPU_ID) ==="
  if CUDA_VISIBLE_DEVICES=$GPU_ID python /home/lxm/EmoPredictor/evaluate.py --audio_dir "$OUT/v3" --output_csv "$OUT/emopred_v3.csv" && \
     python -u scripts/eval_v3_100.py --stage score_emo --output-dir "$OUT"; then
    break
  fi
  sleep 30
done

# Stage 3: Offline CLAP & VGGish FAD
conda activate eval
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/lxm/EMusic/models/huggingface
while true; do
  pick_gpu
  echo "=== [3/3] Offline CLAP & VGGish FAD scoring (GPU=$GPU_ID) ==="
  if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_v3_100.py --stage score_clap_fad --output-dir "$OUT"; then
    break
  fi
  sleep 30
done
echo "=== V3 EVAL COMPLETE: $OUT/summary.json ==="
