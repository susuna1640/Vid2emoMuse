#!/usr/bin/env bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse

MODES=("vid2emomuse_auto_va" "musicgen_medium_emo_prompt")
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
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU $GPU_ID stably has ${GPU_FREE} MiB free -> launching!"
        return 0
      fi
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU $idx has ${free} MiB free (confirming stability 1/2)..."
      sleep 10
    else
      stable=0
      last_idx=""
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for GPU (>= ${MIN_FREE_MB} MiB free); best is GPU ${idx} (${free} MiB free)..."
      sleep 30
    fi
  done
}

for MODE in "${MODES[@]}"; do
  OUT_DIR="outputs/baselines_100/${MODE}"
  mkdir -p "$OUT_DIR"
  if [ -f "${OUT_DIR}/summary.json" ]; then
    echo "=== [SKIP] ${MODE} already complete ==="
    continue
  fi

  echo "============================================================"
  echo "=== [BASELINE] ${MODE} ==="
  echo "============================================================"

  conda activate genmusic
  while true; do
    pick_gpu
    BS=4
    if [ "$GPU_FREE" -ge 28000 ]; then
      BS=8
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [1/3] Generating 100 test songs for ${MODE} (GPU=${GPU_ID}, bs=${BS})..."
    if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_baselines_100.py \
         --stage generate --mode "$MODE" --output-dir "$OUT_DIR" --batch-size "$BS"; then
      break
    fi
    sleep 30
  done

  while true; do
    pick_gpu
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [2/3] EmoPredictor scoring for ${MODE} (GPU=${GPU_ID})..."
    if CUDA_VISIBLE_DEVICES=$GPU_ID python /home/lxm/EmoPredictor/evaluate.py \
         --audio_dir "${OUT_DIR}/wavs" --output_csv "${OUT_DIR}/emopred_${MODE}.csv" && \
       python -u scripts/eval_baselines_100.py \
         --stage score_emo --mode "$MODE" --output-dir "$OUT_DIR"; then
      break
    fi
    sleep 30
  done

  conda activate eval
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_HOME=/home/lxm/EMusic/models/huggingface
  while true; do
    pick_gpu
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [3/3] Offline CLAP & FAD for ${MODE} (GPU=${GPU_ID})..."
    if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_baselines_100.py \
         --stage score_clap_fad --mode "$MODE" --output-dir "$OUT_DIR"; then
      break
    fi
    sleep 30
  done

  echo "=== [DONE] ${MODE}: ${OUT_DIR}/summary.json ==="
done

echo "=== ALL ZERO-RETRAIN BASELINES COMPLETE ==="
