# Frozen MusicGen MERT-Bridge Adaptation

## Intent

Add a two-stage, local-only MERT supervision path to the existing continuous
valence-arousal (VA) MusicGen adapter. The base MusicGen LM, T5 conditioner,
EnCodec and MERT encoder remain frozen. The first stage calibrates a small
bridge from emotional-caption MusicGen hidden states to MERT features from the
reference audio. The second stage freezes that bridge and trains only the
existing VA adapter using real-audio token CE plus teacher MERT-space
distillation.

This is a LARA-style representation-alignment baseline adapted to the current
EmotiCrafter-style residual condition adapter. It does not claim counterfactual
VA control, reward optimisation, or a new audio-emotion estimator.

## Assumptions and non-goals

- MERT is already available locally at `models/MERT-v1-330M`; all loading is
  `local_files_only=True`, with no download fallback.
- MERT determines its own expected sample rate from its local processor/config;
  extraction resamples mono audio to that rate.
- MERT is evaluated under `torch.no_grad()` and never registered in an
  optimiser or a checkpoint as a copied model.
- Version 1 has no shuffled-VA/negative-condition loss and no logits KL in its
  adapter objective. The existing CE+KL trainer remains a baseline.
- Generated audio never passes through MERT during training. MERT encodes
  reference audio only while calibrating the Bridge; stage two compares frozen
  Bridge projections of teacher and student hidden states.

## Data flow

```text
reference audio --> frozen MERT --> cached, windowed Z_audio
emotional caption + real EnCodec history --> frozen MusicGen --> H_teacher --> frozen Bridge B --> Z_teacher
neutral caption + VA adapter + real EnCodec history --> frozen MusicGen --> H_student --> frozen B --> Z_student
H_student --> frozen MusicGen output projection --> token CE
```

The bridge output and cached MERT targets use matching non-overlapping time
windows (default: six five-second windows for a thirty-second clip).

## Objective and stages

`d` is masked Smooth L1 plus masked cosine distance. All MERT targets are
normalised with mean/std fitted only on the training split.

### Stage 1: bridge calibration

Freeze MusicGen, T5, EnCodec and MERT. Feed the emotional caption and real
audio code history through MusicGen. Train only bridge `B`:

```text
L_bridge = d(B(H_teacher), Z_audio)
```

Choose `bridge_best.pt` using held-out MERT loss. It contains bridge weights,
MERT configuration/identity, MERT normalisation statistics, split identity and
the source MusicGen/T5 configuration.

### Stage 2: VA-adapter training

Load and freeze the selected bridge. Feed both the emotional-text teacher and
the neutral-caption-plus-VA student through frozen MusicGen on the same real
audio history. Train the adapter only:

```text
L_adapter = CE(student_logits, real_EnCodec_tokens)
          + lambda_mert * d(B(H_student), stopgrad(B(H_teacher)))
```

Stage two derives valid Bridge windows from the real-audio duration and token
mask; it does not load MERT features. The final adapter checkpoint records the
immutable bridge checkpoint identity, MERT configuration and objective identity
for reproducibility. Generation remains adapter-only; it does not require MERT
or the bridge.

## Interfaces

- `MERTEncoder`: local MERT loading, deterministic waveform feature extraction
  and fixed-window pooling.
- `MERTBridge`: masked codebook/time pooling, learnable-query cross-attention
  resampling, and projection from MusicGen LM dimension to MERT dimension.
- `mert_alignment_loss`: numerically safe masked Smooth L1/cosine loss.
- MusicGen `compute_predictions` gains an opt-in hidden-state return; existing
  logits-only callers retain their current behavior. Returned hidden states are
  mapped through the same codebook interleaving pattern as logits and carry a
  valid-position mask.

## Caching

The feature cache gains optional MERT entries. Its identity includes audio file
metadata, local MERT file metadata, feature layer, processor sample rate,
window duration, MERT feature dimension and cache schema version. Cache payload
stores `[windows, feature_dim]` FP32 features and a boolean window mask.

## Commands

1. `python scripts/cache_mert_features.py --config configs/va_mert.json`
2. `torchrun --standalone --nproc_per_node=2 scripts/train_mert_bridge.py --config configs/va_mert.json`
3. `torchrun --standalone --nproc_per_node=2 scripts/train_va_mert.py --config configs/va_mert.json --bridge-checkpoint .../bridge_best.pt`

No existing CE+KL command is replaced.

## Validation

- Unit tests cover local MERT loader arguments, window pooling/masks, cache
  identity invalidation, bridge shapes/masking, loss masking and frozen-gradient
  boundaries.
- A mock MusicGen test confirms opt-in hidden-state alignment uses the same
  valid mask as logits.
- A CUDA preflight runs one batch of each stage and checks finite loss plus
  gradients only on the intended trainable modules.
- Required experiment cells: CE; existing CE+KL; CE+MERT. Report token CE,
  MERT alignment metrics, fixed-seed VA sweeps, shuffled-VA diagnostics and
  independent generated-audio evaluation before claiming emotion control.
