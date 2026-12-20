"""Temporally aligned MusicGen-to-MERT representation bridge."""

import torch
import torch.nn.functional as F
from torch import nn

from .mert import window_index_range


BRIDGE_TYPE = "temporal_mert_bridge_v2"


def pool_musicgen_windows(sequence, sequence_mask, valid_steps, valid_seconds,
                           num_windows, window_seconds):
    """Pool MusicGen states into the physical windows used by cached MERT targets."""
    if sequence.ndim != 3 or sequence_mask.shape != sequence.shape[:2]:
        raise ValueError("Expected MusicGen sequence [batch, steps, dim] and aligned mask")
    if valid_steps.shape != (sequence.shape[0],) or valid_seconds.shape != (sequence.shape[0],):
        raise ValueError("valid_steps and valid_seconds must contain one value per batch item")
    if num_windows < 1 or window_seconds <= 0:
        raise ValueError("num_windows and window_seconds must be positive")
    values = sequence.new_zeros(sequence.shape[0], num_windows, sequence.shape[-1])
    mask = torch.zeros(sequence.shape[0], num_windows, dtype=torch.bool, device=sequence.device)
    for batch_index in range(sequence.shape[0]):
        steps = int(valid_steps[batch_index].item())
        seconds = float(valid_seconds[batch_index].item())
        if steps < 1 or steps > sequence.shape[1] or seconds <= 0:
            raise ValueError("Invalid valid_steps or valid_seconds for MusicGen window pooling")
        for window_index in range(num_windows):
            start = window_index * window_seconds
            end = min(start + window_seconds, seconds)
            if end <= start:
                continue
            first, last = window_index_range(steps, seconds, start, end)
            selected = sequence[batch_index, first:last]
            selected_mask = sequence_mask[batch_index, first:last]
            if bool(selected_mask.any()):
                values[batch_index, window_index] = selected[selected_mask].mean(dim=0)
                mask[batch_index, window_index] = True
    return values, mask


class TemporalFusionBlock(nn.Module):
    """Window-level temporal self-attention followed by a residual FFN."""

    def __init__(self, hidden_dim, num_heads, ffn_multiplier, dropout):
        super().__init__()
        ffn_dim = hidden_dim * ffn_multiplier
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )

    @staticmethod
    def _mask(values, mask):
        return values * mask.unsqueeze(-1).to(dtype=values.dtype)

    def forward(self, windows, window_mask, safe_key_padding_mask):
        normalized = self.self_norm(windows)
        attended, _ = self.self_attention(normalized, normalized, normalized,
                                          key_padding_mask=safe_key_padding_mask,
                                          need_weights=False)
        windows = self._mask(windows + attended, window_mask)
        return self._mask(windows + self.ffn(self.ffn_norm(windows)), window_mask)


class MERTBridge(nn.Module):
    """Align MusicGen states with physical MERT windows through temporal fusion."""

    def __init__(self, lm_dim, mert_dim, num_windows, window_seconds,
                 hidden_dim=512, num_heads=8, num_layers=2, ffn_multiplier=4,
                 dropout=0.1):
        super().__init__()
        if min(lm_dim, mert_dim, num_windows, hidden_dim, num_heads, num_layers,
               ffn_multiplier) < 1:
            raise ValueError("Bridge dimensions and counts must be positive")
        if hidden_dim % num_heads:
            raise ValueError("Bridge hidden_dim must be divisible by num_heads")
        if window_seconds <= 0 or not 0 <= dropout < 1:
            raise ValueError("window_seconds must be positive and dropout must be in [0, 1)")
        self.settings = {
            "lm_dim": lm_dim,
            "mert_dim": mert_dim,
            "num_windows": num_windows,
            "window_seconds": window_seconds,
            "hidden_dim": hidden_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "ffn_multiplier": ffn_multiplier,
            "dropout": dropout,
        }
        self.input_norm = nn.LayerNorm(lm_dim)
        self.input_projection = nn.Linear(lm_dim, hidden_dim)
        self.window_position_embedding = nn.Embedding(num_windows, hidden_dim)
        self.blocks = nn.ModuleList(
            TemporalFusionBlock(hidden_dim, num_heads, ffn_multiplier, dropout)
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, mert_dim)

    def forward(self, hidden, hidden_mask, valid_steps, valid_seconds, return_mask=False):
        """Map `[B, K, T, D]` LM states to time-aligned `[B, windows, M]` features."""
        if hidden.ndim != 4 or hidden_mask.shape != hidden.shape[:3]:
            raise ValueError("Expected hidden [batch, codebooks, steps, dim] and aligned mask")
        if hidden.shape[-1] != self.settings["lm_dim"]:
            raise ValueError("MusicGen hidden dimension does not match bridge settings")
        mask = hidden_mask.bool()
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        # ``where`` prevents padded NaNs from poisoning the codebook reduction.
        sequence = torch.where(mask.unsqueeze(-1), hidden, torch.zeros_like(hidden))
        sequence = sequence.sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        sequence_mask = mask.any(dim=1)
        sequence = self.input_projection(self.input_norm(sequence.float()))
        windows, window_mask = pool_musicgen_windows(
            sequence, sequence_mask, valid_steps, valid_seconds,
            self.settings["num_windows"], self.settings["window_seconds"],
        )
        positions = torch.arange(self.settings["num_windows"], device=windows.device)
        windows = windows + self.window_position_embedding(positions).unsqueeze(0)
        windows = windows * window_mask.unsqueeze(-1).to(windows.dtype)
        # MultiheadAttention forbids entirely masked rows. They are reset to
        # zero after every residual update, preserving their semantic padding.
        safe_mask = window_mask.clone()
        safe_mask[~safe_mask.any(dim=1), 0] = True
        safe_key_padding_mask = ~safe_mask
        for block in self.blocks:
            windows = block(windows, window_mask, safe_key_padding_mask)
        prediction = self.output_projection(self.output_norm(windows))
        prediction = prediction * window_mask.unsqueeze(-1).to(prediction.dtype)
        return (prediction, window_mask) if return_mask else prediction


def mert_alignment_loss(prediction, target, mask, smooth_l1_weight=1.0, cosine_weight=1.0):
    """Masked Smooth L1 + cosine feature alignment, reduced per valid window."""
    if prediction.shape != target.shape or mask.shape != prediction.shape[:2]:
        raise ValueError("MERT predictions, targets, and mask have incompatible shapes")
    if smooth_l1_weight < 0 or cosine_weight < 0 or smooth_l1_weight + cosine_weight <= 0:
        raise ValueError("At least one non-negative MERT loss weight must be positive")
    valid = mask.bool()
    count = int(valid.sum().item())
    if count == 0:
        raise ValueError("No valid MERT feature windows")
    actual = prediction[valid].float()
    expected = target.detach()[valid].float()
    smooth_l1 = F.smooth_l1_loss(actual, expected, reduction="mean")
    cosine = (1 - F.cosine_similarity(actual, expected, dim=-1)).mean()
    loss = smooth_l1_weight * smooth_l1 + cosine_weight * cosine
    return {"loss": loss, "smooth_l1": smooth_l1, "cosine": cosine, "windows": count}
