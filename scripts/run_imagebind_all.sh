#!/usr/bin/env bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
cd /home/lxm/Vid2emoMuse

CKPT=/home/lxm/ImageBind/.checkpoints/imagebind_huge.pth
EXPECTED_SIZE=4803584173

while true; do
  SZ=0
  if [ -f "$CKPT" ]; then
    SZ=$(stat -c%s "$CKPT" 2>/dev/null || echo 0)
  fi
  if [ "$SZ" -ge "$EXPECTED_SIZE" ]; then
    echo "[$(date '+%H:%M:%S')] imagebind_huge.pth ready (${SZ} bytes)!"
    break
  fi
  echo "[$(date '+%H:%M:%S')] Waiting for imagebind_huge.pth download (${SZ}/${EXPECTED_SIZE} bytes)..."
  sleep 30
done

# Wait for VidMuse to finish on GPU 0 so ImageBind gets clean GPU 0 and scores VidMuse too!
while [ ! -f outputs/baselines/vidmuse_100/summary.json ]; do
  echo "[$(date '+%H:%M:%S')] Waiting for VidMuse on GPU 0 to finish..."
  sleep 30
done

conda activate genmusic
echo "[$(date '+%H:%M:%S')] Running ImageBind 100-video alignment evaluation on GPU 0..."
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_imagebind_100.py
echo "[$(date '+%H:%M:%S')] IMAGEBIND BATCH EVAL COMPLETE!"
