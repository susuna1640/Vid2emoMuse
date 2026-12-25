#!/usr/bin/env bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse

# Default ordered ablation queue (can override by passing variant names as args)
if [ "$#" -gt 0 ]; then
  VARIANTS=("$@")
else
  VARIANTS=(
    "abl1_lora_only"
    "abl2_adapter_only"
    "abl3_no_rhythm"
    "abl4_intrusive_lora"
    "abl5_joint_tok"
  )
fi

TRAIN_MIN_FREE_MB=18000
EVAL_MIN_FREE_MB=15000

pick_gpu() {
  local min_mb="$1"
  local stable=0
  local last_idx=""
  while true; do
    local best idx free
    best=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -k2 -nr | head -n1)
    idx=$(echo "$best" | cut -d, -f1 | tr -d " ")
    free=$(echo "$best" | cut -d, -f2 | tr -d " ")
    if [ "$free" -ge "$min_mb" ]; then
      if [ "$idx" = "$last_idx" ]; then
        stable=$((stable + 1))
      else
        stable=1
        last_idx="$idx"
      fi
      if [ "$stable" -ge 2 ]; then
        GPU_ID="$idx"
        GPU_FREE="$free"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU $GPU_ID stably has ${GPU_FREE} MiB free (>= ${min_mb}) -> launching!"
        return 0
      fi
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU $idx has ${free} MiB free (confirming stability 1/2)..."
      sleep 15
    else
      stable=0
      last_idx=""
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for GPU (>= ${min_mb} MiB free); best is GPU ${idx} (${free} MiB free)..."
      sleep 30
    fi
  done
}

for NAME in "${VARIANTS[@]}"; do
  CFG="configs/ablations/${NAME}.json"
  CKPT_DIR="checkpoints/${NAME}"
  OUT_DIR="outputs/ablations/${NAME}"
  mkdir -p "$CKPT_DIR" "$OUT_DIR"

  if [ -f "${OUT_DIR}/summary.json" ]; then
    echo "=== [SKIP] ${NAME} already evaluated (${OUT_DIR}/summary.json) ==="
    continue
  fi

  echo "============================================================"
  echo "=== [VARIANT] ${NAME} | config=${CFG} ==="
  echo "============================================================"

  # 1. Train (with epoch-level auto-resume on OOM/contention)
  conda activate genmusic
  if [ ! -f "${CKPT_DIR}/DONE" ]; then
    while true; do
      pick_gpu "$TRAIN_MIN_FREE_MB"
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting/resuming training ${NAME} on GPU ${GPU_ID}..."
      if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/train_va_v3.py --config "$CFG"; then
        touch "${CKPT_DIR}/DONE"
        break
      fi
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training ${NAME} interrupted (likely OOM/contention), retrying in 45s..."
      sleep 45
    done
  else
    echo "=== [SKIP TRAIN] ${NAME} already trained (${CKPT_DIR}/DONE) ==="
  fi

  # 2. Generate 100 video test songs (resumable per song)
  while true; do
    pick_gpu "$EVAL_MIN_FREE_MB"
    BS=4
    if [ "$GPU_FREE" -ge 30000 ]; then
      BS=8
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [1/3] Generating 100 test songs for ${NAME} (GPU=${GPU_ID}, bs=${BS})..."
    if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_v3_ablation.py \
         --stage generate --config "$CFG" --checkpoint "${CKPT_DIR}/best.pt" \
         --name "$NAME" --output-dir "$OUT_DIR" --batch-size "$BS"; then
      break
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Generation for ${NAME} interrupted, retrying in 30s..."
    sleep 30
  done

  # 3. EmoPredictor scoring
  while true; do
    pick_gpu "$EVAL_MIN_FREE_MB"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [2/3] EmoPredictor scoring for ${NAME} (GPU=${GPU_ID})..."
    if CUDA_VISIBLE_DEVICES=$GPU_ID python /home/lxm/EmoPredictor/evaluate.py \
         --audio_dir "${OUT_DIR}/wavs" --output_csv "${OUT_DIR}/emopred_${NAME}.csv" && \
       python -u scripts/eval_v3_ablation.py \
         --stage score_emo --config "$CFG" --checkpoint "${CKPT_DIR}/best.pt" \
         --name "$NAME" --output-dir "$OUT_DIR"; then
      break
    fi
    sleep 30
  done

  # 4. Offline CLAP & VGGish FAD
  conda activate eval
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_HOME=/home/lxm/EMusic/models/huggingface
  while true; do
    pick_gpu "$EVAL_MIN_FREE_MB"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [3/3] Offline CLAP & FAD for ${NAME} (GPU=${GPU_ID})..."
    if CUDA_VISIBLE_DEVICES=$GPU_ID python -u scripts/eval_v3_ablation.py \
         --stage score_clap_fad --config "$CFG" --checkpoint "${CKPT_DIR}/best.pt" \
         --name "$NAME" --output-dir "$OUT_DIR"; then
      break
    fi
    sleep 30
  done

  echo "=== [DONE] ${NAME}: ${OUT_DIR}/summary.json ==="
done

echo "=== ALL QUEUED ABLATIONS COMPLETE ==="
