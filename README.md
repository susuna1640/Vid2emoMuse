# Vid2emoMuse: continuous VA conditioning by MusicGen behavior distillation

This implementation uses the existing DEAM captions unchanged. A residual
emotion-injection Transformer adapter is trained while MusicGen-medium, its
T5-base conditioner and EnCodec stay frozen. Its V/A injection layout is inspired
by EmotiCrafter, but it does not reuse that SDXL-specific code or its
feature-regression objective.

## Model and objective

- Separate scalar encoders map V and A from `1 → H → H` with SiLU.
- Project each frozen text condition from `D` into an `H`-dimensional internal space,
  add learned position embeddings, then apply twelve Emotion Injection Transformer blocks.
- Every block performs text self-attention, V cross-attention, A cross-attention and
  an `H → 4H → H` FFN; the output is projected back to `D` as a residual.
- Final condition: `E_student = (E_neutral + scale * residual) * text_mask`.
- The final residual projection starts at zero, preserving the native condition initially.
- `D` comes from `model.lm.dim`: **1536 for medium**, 1024 for small. T5-base's native
  768-dimensional output uses the original checkpoint's frozen projection to D.

The default adapter is `H=512`, twelve layers, eight attention heads and a fourfold
FFN expansion.  It is a distinct checkpoint architecture; an older MLP-adapter
checkpoint cannot be resumed or used for generation with this configuration.

Both branches see **the same real EnCodec token history**. The frozen teacher uses
the emotional caption; the student uses the neutral caption and numeric VA. The
objective is real-audio token CE plus `lambda_kd * T² KL(p_teacher/T || p_student/T)`.
The KL compares vocabulary distributions, not independently sampled sequences.
AudioCraft already aligns logits with targets; no extra target shift is applied.
Only valid audio and codebook-pattern positions participate in either loss.
Text sequences may have different lengths. There is no topology or attribute loss.

The teacher forward has no gradient graph. The student forward through frozen
MusicGen **does** retain a graph so gradients reach the adapter. The backbone stays
in eval mode, while the adapter trains. Each GPU holds one frozen backbone shared
between sequential teacher/student forwards; only the adapter is wrapped in DDP.

## Server setup

Use the existing `genmusic` environment on the two 48 GB A6000 GPUs. No EmotiCrafter
environment installation is needed. Put this project at the server's Vid2emoMuse root:

```text
Vid2emoMuse/
  audiocraft/
  EmotiCrafter/
  DEAM/deam_annotation.csv
  DEAM/DEAM_processed/<song_id>.wav  (also supports flac, mp3, ogg, m4a)
  models/musicgen-medium/state_dict.bin
  models/musicgen-medium/compression_state_dict.bin
  models/t5-base/                  (tokenizer + config + pretrained weights)
  configs/va_kd.json
  Vid2emoMuse/
  scripts/
```

These must be **AudioCraft-format** MusicGen files, not only Hugging Face
Transformers-format `model.safetensors`. Relative configuration paths resolve from
this project root; absolute server paths can also be set in `configs/va_kd.json`.
The small AudioCraft source change adds `AUDIOCRAFT_T5_PATH`, preserving the
checkpoint's logical T5 name/dimension while loading the local tokenizer/weights.
The commands set this variable automatically.

## Prepare and train

```bash
conda activate genmusic
python scripts/prepare_va_data.py
# Optional: cache once on one GPU. Otherwise each training rank caches on demand.
python scripts/cache_va_features.py --device cuda:0
torchrun --standalone --nproc_per_node=2 scripts/train_va_kd.py
```

Or run `bash scripts/run_va_kd.sh` after activating the environment. Defaults:
30-second audio, BF16, PyTorch activation checkpointing, per-GPU batch size 1,
four-step gradient accumulation (effective batch size 8 on two GPUs), AdamW at
1e-4, 20 target epochs, `lambda_kd=1`, and temperature 1. These are starting
hyperparameters, not experimentally optimized settings. Adjust the JSON to run
CE-only (`lambda_kd=0`) or change the distillation weight.

To start a fresh 20-epoch run and then evaluate
student, neutral and shuffled VA on the validation split, run:

```bash
bash scripts/run_va_kd_retrain.sh
```

This creates a unique `checkpoints/va_kd_retrain_*` directory and prints its
path before training; it never resumes or overwrites an older run. The final
diagnostics are saved as `evaluation_val.json`. The architecture and CE/KL
weights remain the original baseline, so the run tests the numerical fixes; it
does not by itself guarantee that the adapter uses VA or controls emotion.

## Optional MERT-bridge training

`configs/va_mert.json` adds a separate, local-only two-stage alternative to
the CE+KL baseline. It expects a MERT checkpoint at `models/MERT-v1-330M/`; loading is
strictly local and never downloads weights. The MERT encoder, MusicGen, T5 and
EnCodec remain frozen.

First cache windowed MERT features, then calibrate a temporally aligned bridge
from frozen MusicGen hidden states under emotional captions to the corresponding
real-audio MERT features. The bridge first pools MusicGen states into the same
physical five-second windows used by MERT, then applies two window-level
self-attention/FFN fusion blocks. Finally freeze that bridge and train the
existing VA adapter with GT token CE plus teacher MERT-space distillation: the
student's bridge projection is aligned with the frozen emotional-text teacher's
projection. The adapter stage does **not** use the CE+KL teacher-logit loss;
retain the original trainer as its baseline.

```bash
conda activate genmusic
python scripts/prepare_va_data.py --config configs/va_mert.json
python scripts/cache_mert_features.py --config configs/va_mert.json --device cuda:0
torchrun --standalone --nproc_per_node=2 scripts/train_mert_bridge.py \
  --config configs/va_mert.json
torchrun --standalone --nproc_per_node=2 scripts/train_va_mert.py \
  --config configs/va_mert.json \
  --bridge-checkpoint checkpoints/mert_bridge/bridge_best.pt
```

### Direct GT-MERT ablation

Experiment 2's direct-GT-MERT ablation intentionally skips Stage 1 and
does not execute an emotional-text teacher.  It jointly trains a newly
initialised Bridge and the VA Adapter with token CE plus alignment to the
normalised, cached real-audio MERT windows.  This is a separate training
path from the two-stage method above, so it cannot alter its checkpoints
or behaviour.

```bash
conda activate genmusic
python scripts/prepare_va_data.py --config configs/va_mert_direct.json
python scripts/cache_mert_features.py --config configs/va_mert_direct.json --device cuda:0
torchrun --standalone --nproc_per_node=2 scripts/train_va_direct_mert.py \
  --config configs/va_mert_direct.json
```

The saved checkpoint remains generation-compatible with
`scripts/generate_va_kd.py`; the Bridge and MERT are training-only.

MERT features are cached separately from EnCodec/T5 features **for MERT-supervised
training only**. Their cache identity includes the local MERT checkpoint
metadata, feature layer, processor sample rate, duration and pooling-window
configuration. The EnCodec/T5 token cache schema records the actual
pre-resampling audio duration so the Bridge and MERT targets use the same
physical window boundaries. Bridge checkpoints also store their temporal-
alignment identity and train-split MERT normalisation statistics. Stage-two
adapter training does not load MERT or its feature cache; it runs the frozen
emotional-text teacher and frozen Bridge online. The final adapter checkpoint
records the Bridge path, settings and objective identity for provenance, but
generation continues to use only MusicGen and the adapter.

Splits are song-level, disjoint and stratified by VA quadrant (zero is assigned
to the positive side). The checked-in split contains **1010 train / 126 val /
126 test** songs. Never split crops from one song across subsets. The preparation
command reuses and validates existing splits rather than silently reshuffling.
For local metadata inspection without remote audio, use
`python scripts/prepare_va_data.py --metadata-only`.

Frozen EnCodec tokens and both T5 conditions are cached per song. Cache identities
include the audio/checkpoint file metadata, captions, duration, sample rate and
precision so changed inputs do not reuse stale features. Full teacher logits are
computed online, avoiding a large logits cache. Short audio is padded, but its
padded positions are excluded from losses.

Training writes `latest.pt`, `best.pt`, `history.json`, `train.log`, `run_config.json`
and optional TensorBoard logs under `checkpoints/va_kd/`. **Best** means minimum
held-out mean `CE + lambda_kd * KL`, not a guarantee of best perceived emotion.
The checkpoint contains the adapter, optimizer/scaler, dataset splits and per-rank
RNG state, not a copy of the frozen MusicGen weights.

```bash
torchrun --standalone --nproc_per_node=2 scripts/train_va_kd.py \
  --resume checkpoints/va_kd/latest.pt --epochs 40
```

`--epochs` is the total target. Resume uses the original GPU count and restores
optimizer/scaler and RNG states. An optional `--max-steps 2` can check execution;
if it ends mid-epoch, resume deliberately replays that epoch rather than claiming
an exact mid-epoch continuation.

## Held-out prediction diagnostics

```bash
python scripts/train_va_kd.py --evaluate-only --split test \
  --checkpoint checkpoints/va_kd/best.pt
```

This evaluates student, unmodified neutral text, and shuffled VA on the same test
audio histories, producing `evaluation_test.json`. Validation during training uses
only the validation subset; do not use test results to select checkpoints.
These CE/KL measurements diagnose prediction behavior, **not generated-audio VA
accuracy**. An independent music emotion estimator and/or listening evaluation is
still needed for claims of emotional controllability.

## Generate and compare

```bash
# Same text and same seed at every VA grid position (25 clips by default).
python scripts/generate_va_kd.py --grid \
  --prompt "A piano instrumental with acoustic accompaniment." \
  --output-dir outputs/va_grid

# Separate V sweep; keep A fixed. Use --axis arousal for the other direction.
python scripts/generate_va_kd.py --axis valence --arousal 0 \
  --output-dir outputs/v_sweep

# Same held-out songs/seeds for all four conditions.
python scripts/generate_va_kd.py --split test --limit 4 --mode student --output-dir outputs/student
python scripts/generate_va_kd.py --split test --limit 4 --mode teacher --output-dir outputs/teacher
python scripts/generate_va_kd.py --split test --limit 4 --mode neutral --output-dir outputs/neutral
python scripts/generate_va_kd.py --split test --limit 4 --mode shuffled --output-dir outputs/shuffled
```

Generation defaults to 15 seconds, CFG 3, temperature 1 and top-k 250. It uses the
same adapter implementation as training through a condition-provider wrapper;
the original autoregressive sampler/codebook pattern is unchanged. CFG's null
branch bypasses the emotion residual, while an actual VA `[0,0]` remains enabled.
Padding stays zero even after the residual has learned a nonzero bias.

For an adapter trained with the MERT-bridge objective, use the same generator but
point it to the MERT configuration and final adapter checkpoint:

```bash
python scripts/generate_va_kd.py \
  --config configs/va_mert.json \
  --checkpoint checkpoints/va_mert/best.pt \
  --prompt "A piano instrumental with acoustic accompaniment." \
  --valence 0.4 --arousal 0.2 \
  --output-dir outputs/va_mert
```

Use `--seeds 1234 5678 9012` for several paired seeds. Output includes float WAVs
and `manifest.json` with the prompt, input VA, seed and basic amplitude/silence
statistics. These statistics do not assess musicality or emotion. Default VA sweep
values are `[-0.4,-0.2,0,0.2,0.4]`, avoiding claims about unobserved extremes.

## Checks

```bash
python -m unittest discover -s tests -v
```

Metadata tests require only Python. Numerical tests require PyTorch and cover
zero-residual initialization, padding/null-CFG behavior, masked forward KL,
detached teacher targets and gradients through a frozen backbone into both VA
encoders. Full MusicGen-medium/CUDA execution must be checked on the server with
the real audio and local model files.
