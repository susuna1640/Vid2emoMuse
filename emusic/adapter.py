"""Emotion-injection Transformer adapter for frozen MusicGen text conditions."""

import math

import torch
from torch import nn


class EmotionScalarMLP(nn.Module):
    """Encode a continuous emotion scalar in [-1, 1] into emotion condition tokens.

    Combines the raw scalar with multi-frequency sinusoidal features so fine
    continuous shifts remain well-resolved, then maps them through a normalized
    MLP into ``num_tokens`` distinct token embeddings for cross-attention.
    """

    def __init__(self, hidden_dim, num_tokens=4, num_frequencies=16,
                 mlp_multiplier=2, dropout=0.1):
        super().__init__()
        if min(hidden_dim, num_tokens, mlp_multiplier) < 1:
            raise ValueError("EmotionScalarMLP dimensions and token count must be positive")
        if num_frequencies < 0:
            raise ValueError("num_frequencies must be non-negative")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.hidden_dim = hidden_dim
        self.num_tokens = num_tokens
        self.num_frequencies = num_frequencies
        if num_frequencies > 0:
            freqs = torch.logspace(math.log10(0.5), math.log10(4.0), num_frequencies) * math.pi
        else:
            freqs = torch.empty(0)
        self.register_buffer("frequencies", freqs, persistent=False)
        in_dim = 1 + 2 * num_frequencies
        mlp_dim = hidden_dim * mlp_multiplier
        self.net = nn.Sequential(
            nn.Linear(in_dim, mlp_dim),
            nn.SiLU(),
            nn.LayerNorm(mlp_dim),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, mlp_dim),
            nn.SiLU(),
            nn.LayerNorm(mlp_dim),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, num_tokens * hidden_dim),
        )
        self.slot_embedding = nn.Parameter(torch.empty(1, num_tokens, hidden_dim))
        nn.init.normal_(self.slot_embedding, std=0.02)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def _encode_scalar(self, scalar):
        if scalar.ndim == 1:
            scalar = scalar.unsqueeze(-1)
        if scalar.ndim != 2 or scalar.shape[-1] != 1:
            raise ValueError("Expected emotion scalar of shape [batch, 1]")
        scalar = scalar.float()
        if self.num_frequencies == 0:
            return scalar
        angles = scalar * self.frequencies.to(device=scalar.device, dtype=scalar.dtype).unsqueeze(0)
        return torch.cat([scalar, torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, scalar):
        features = self._encode_scalar(scalar)
        tokens = self.net(features).view(features.shape[0], self.num_tokens, self.hidden_dim)
        return self.output_norm(tokens + self.slot_embedding.to(dtype=tokens.dtype))


class EmotionInjectionBlock(nn.Module):
    """Pre-norm text self-attention, parallel decoupled V/A cross-attention, and FFN."""

    def __init__(self, hidden_dim, num_heads, ffn_multiplier, dropout=0.1):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("Block dropout must be in [0, 1)")
        ffn_dim = hidden_dim * ffn_multiplier
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.self_dropout = nn.Dropout(dropout)

        # Shared pre-norm query feeds valence and arousal cross-attention in parallel
        # so neither emotion dimension has an ordering bias over the other.
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.valence_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.arousal_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.valence_scale = nn.Parameter(torch.ones(1))
        self.arousal_scale = nn.Parameter(torch.ones(1))
        self.valence_dropout = nn.Dropout(dropout)
        self.arousal_dropout = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _mask(hidden, text_mask):
        return hidden * text_mask.unsqueeze(-1).to(dtype=hidden.dtype)

    def forward(self, hidden, text_mask, safe_key_padding_mask, valence, arousal,
                valence_scale=1.0, arousal_scale=1.0):
        normalized = self.self_norm(hidden)
        attended, _ = self.self_attention(normalized, normalized, normalized,
                                          key_padding_mask=safe_key_padding_mask,
                                          need_weights=False)
        hidden = self._mask(hidden + self.self_dropout(attended), text_mask)

        cross_query = self.cross_norm(hidden)
        valence_injected, _ = self.valence_attention(
            cross_query, valence, valence, need_weights=False,
        )
        arousal_injected, _ = self.arousal_attention(
            cross_query, arousal, arousal, need_weights=False,
        )
        v_coeff = self.valence_scale.to(dtype=valence_injected.dtype) * valence_scale
        a_coeff = self.arousal_scale.to(dtype=arousal_injected.dtype) * arousal_scale
        hidden = self._mask(
            hidden
            + self.valence_dropout(v_coeff * valence_injected)
            + self.arousal_dropout(a_coeff * arousal_injected),
            text_mask,
        )

        hidden = self._mask(hidden + self.ffn(self.ffn_norm(hidden)), text_mask)
        return hidden


class VATextAdapter(nn.Module):
    """Map neutral text plus VA to a residual with a decoupled cross-attention Transformer.

    MusicGen-medium supplies ``text_dim=1536`` conditions.  The adapter projects
    them into a compact hidden space, applies position-aware text self-attention
    and parallel decoupled valence/arousal cross-attention in each block, then
    projects a residual back to the original condition space.  The output
    projection starts at zero so the adapter is an exact identity before training.
    """

    def __init__(self, text_dim, hidden_dim=512, num_layers=6, num_heads=8,
                 ffn_multiplier=4, max_positions=512, residual_scale=1.0,
                 dropout=0.1, emotion_num_tokens=4, emotion_num_frequencies=16,
                 emotion_mlp_multiplier=2, emotion_dropout=None,
                 max_residual_ratio=None):
        super().__init__()
        if min(text_dim, hidden_dim, num_layers, num_heads, ffn_multiplier, max_positions) < 1:
            raise ValueError("Adapter dimensions and layer counts must be positive")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0 <= dropout < 1:
            raise ValueError("Adapter dropout must be in [0, 1)")
        emotion_dropout = dropout if emotion_dropout is None else emotion_dropout
        if not 0 <= emotion_dropout < 1:
            raise ValueError("Adapter emotion_dropout must be in [0, 1)")
        self.settings = dict(
            text_dim=text_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            max_positions=max_positions,
            residual_scale=residual_scale,
            dropout=dropout,
            emotion_num_tokens=emotion_num_tokens,
            emotion_num_frequencies=emotion_num_frequencies,
            emotion_mlp_multiplier=emotion_mlp_multiplier,
            emotion_dropout=emotion_dropout,
            max_residual_ratio=max_residual_ratio,
        )
        if max_residual_ratio is not None and max_residual_ratio <= 0:
            raise ValueError("max_residual_ratio must be positive when set")
        self.text_dim = text_dim
        self.residual_scale = residual_scale
        self.max_residual_ratio = max_residual_ratio
        self.max_positions = max_positions
        self.valence_encoder = EmotionScalarMLP(
            hidden_dim=hidden_dim,
            num_tokens=emotion_num_tokens,
            num_frequencies=emotion_num_frequencies,
            mlp_multiplier=emotion_mlp_multiplier,
            dropout=emotion_dropout,
        )
        self.arousal_encoder = EmotionScalarMLP(
            hidden_dim=hidden_dim,
            num_tokens=emotion_num_tokens,
            num_frequencies=emotion_num_frequencies,
            mlp_multiplier=emotion_mlp_multiplier,
            dropout=emotion_dropout,
        )
        self.input_projection = nn.Linear(text_dim, hidden_dim)
        self.position_embedding = nn.Embedding(max_positions, hidden_dim)
        self.blocks = nn.ModuleList(
            EmotionInjectionBlock(hidden_dim, num_heads, ffn_multiplier, dropout=dropout)
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, text_dim)
        # Identity at initialization. Do not ALSO zero-initialize a trainable gate.
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, text, va, mask, enabled=None, valence_scale=1.0, arousal_scale=1.0):
        if text.ndim != 3 or text.shape[-1] != self.text_dim:
            raise ValueError("Expected text conditions [batch, length, text_dim]")
        if va.shape != (text.shape[0], 2) or mask.shape != text.shape[:2]:
            raise ValueError("VA must be [batch, 2], mask must be [batch, length]")
        if text.shape[1] > self.max_positions:
            raise ValueError(f"Text condition length exceeds max_positions={self.max_positions}")
        if text.shape[1] == 0:
            return text
        # Training batches provide boolean masks, while AudioCraft's generation
        # conditioner can provide integer masks.  MultiheadAttention accepts
        # only bool or floating-point key-padding masks; canonicalise at this
        # boundary so the adapter has identical semantics in both paths.
        mask = mask.to(device=text.device, dtype=torch.bool)
        va = va.to(device=text.device, dtype=torch.float32)
        valence = self.valence_encoder(va[:, :1])
        arousal = self.arousal_encoder(va[:, 1:2])
        positions = torch.arange(text.shape[1], device=text.device)
        hidden = self.input_projection(text.float()) + self.position_embedding(positions).unsqueeze(0)
        hidden = hidden * mask.unsqueeze(-1).to(dtype=hidden.dtype)

        # MultiheadAttention cannot attend over a fully padded sequence.  Give
        # such rows one temporary zero token, then clear every padded position
        # after each residual update; semantically they remain fully padded.
        safe_mask = mask.clone()
        safe_mask[~safe_mask.any(dim=1), 0] = True
        safe_key_padding_mask = ~safe_mask
        for block in self.blocks:
            hidden = block(
                hidden, mask, safe_key_padding_mask, valence, arousal,
                valence_scale=valence_scale, arousal_scale=arousal_scale,
            )
        delta_fp32 = self.output_projection(self.output_norm(hidden))
        if self.max_residual_ratio is not None:
            cap_sq = (float(self.max_residual_ratio) ** 2) * text.float().square().sum(dim=-1, keepdim=True)
            delta_sq = delta_fp32.square().sum(dim=-1, keepdim=True)
            scale = torch.rsqrt(1.0 + delta_sq / (cap_sq + 1e-8))
            delta_fp32 = delta_fp32 * scale
        delta = delta_fp32.to(text.dtype)
        active = mask.to(device=text.device, dtype=text.dtype).unsqueeze(-1)
        if enabled is not None:
            active = active * enabled.to(device=text.device, dtype=text.dtype)[:, None, None]
        return (text + self.residual_scale * delta * active) * mask.unsqueeze(-1).to(text.dtype)


def parse_va(value):
    if value is None or value == "":
        return (0.0, 0.0), False
    values = [float(part) for part in value.split(",")]
    if len(values) != 2 or any(not math.isfinite(v) or abs(v) > 1 for v in values):
        raise ValueError(f"Expected normalized 'valence,arousal', received {value!r}")
    return tuple(values), True


class VAConditioningProvider(nn.Module):
    """Apply the SAME adapter during AudioCraft generation, including batched CFG.

    The extra `va` text field is consumed here, not registered as an extra LM token.
    CFG sets both description and va to None; that branch stays truly unconditional.
    A real [0, 0] VA input remains an enabled, neutral emotion condition.
    """

    def __init__(self, base, adapter, valence_scale=1.0, arousal_scale=1.0, use_rhythm=True):
        super().__init__()
        self.base = base
        self.adapter = adapter
        self.valence_scale = valence_scale
        self.arousal_scale = arousal_scale
        self.use_rhythm = bool(use_rhythm)

    @property
    def conditioners(self):
        return self.base.conditioners

    def tokenize(self, attributes):
        parsed = [parse_va(item.text.get("va")) for item in attributes]
        if self.adapter is not None:
            device = next(self.adapter.parameters()).device
        else:
            device = next(self.base.parameters()).device
        va = torch.tensor([value for value, _ in parsed], device=device)
        enabled = torch.tensor([active for _, active in parsed], dtype=torch.bool, device=device)
        return self.base.tokenize(attributes), va, enabled

    def forward(self, tokenized):
        base_tokens, va, enabled = tokenized
        conditions = dict(self.base(base_tokens))
        if not self.use_rhythm and "self_wav" in conditions:
            sw, sw_mask = conditions["self_wav"]
            conditions["self_wav"] = (torch.zeros_like(sw), torch.zeros_like(sw_mask))
        if self.adapter is not None:
            text, mask = conditions["description"]
            adapted = self.adapter(
                text, va, mask, enabled,
                valence_scale=self.valence_scale,
                arousal_scale=self.arousal_scale,
            )
            if isinstance(adapted, tuple):
                conditions["description"] = adapted
            else:
                conditions["description"] = (adapted, mask)
        return conditions


class EmotionContextBlock(nn.Module):
    """Cross-attend decoupled emotion tokens to read-only neutral text context."""

    def __init__(self, hidden_dim, num_heads, ffn_multiplier=4, dropout=0.1):
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.ctx_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_multiplier),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * ffn_multiplier, hidden_dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, emo, text_ctx, text_key_padding_mask):
        q = self.self_norm(emo)
        sa, _ = self.self_attn(q, q, q, need_weights=False)
        emo = emo + self.dropout(sa)

        cq = self.cross_norm(emo)
        ckv = self.ctx_norm(text_ctx)
        ca, _ = self.cross_attn(cq, ckv, ckv, key_padding_mask=text_key_padding_mask, need_weights=False)
        emo = emo + self.dropout(ca)

        emo = emo + self.ffn(self.ffn_norm(emo))
        return emo


class NonIntrusiveVAAdapter(nn.Module):
    """Non-intrusive decoupled V-A token injector: keeps frozen C_text 100% intact
    and appends K_v + K_a continuous emotion tokens along the sequence dimension.
    """

    def __init__(self, text_dim, hidden_dim=512, num_layers=2, num_heads=8,
                 ffn_multiplier=4, dropout=0.1, emotion_num_tokens=4,
                 emotion_num_frequencies=16, emotion_mlp_multiplier=2,
                 emotion_dropout=None, output_scale=1.0):
        super().__init__()
        emotion_dropout = dropout if emotion_dropout is None else emotion_dropout
        self.settings = dict(
            text_dim=text_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            dropout=dropout,
            emotion_num_tokens=emotion_num_tokens,
            emotion_num_frequencies=emotion_num_frequencies,
            emotion_mlp_multiplier=emotion_mlp_multiplier,
            emotion_dropout=emotion_dropout,
            output_scale=output_scale,
        )
        self.text_dim = text_dim
        self.emotion_num_tokens = emotion_num_tokens
        self.total_emo_tokens = 2 * emotion_num_tokens
        self.output_scale = float(output_scale)

        self.valence_encoder = EmotionScalarMLP(
            hidden_dim=hidden_dim,
            num_tokens=emotion_num_tokens,
            num_frequencies=emotion_num_frequencies,
            mlp_multiplier=emotion_mlp_multiplier,
            dropout=emotion_dropout,
        )
        self.arousal_encoder = EmotionScalarMLP(
            hidden_dim=hidden_dim,
            num_tokens=emotion_num_tokens,
            num_frequencies=emotion_num_frequencies,
            mlp_multiplier=emotion_mlp_multiplier,
            dropout=emotion_dropout,
        )
        self.emo_pos_emb = nn.Parameter(torch.randn(1, self.total_emo_tokens, hidden_dim) * 0.02)
        self.text_ctx_proj = nn.Linear(text_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            EmotionContextBlock(hidden_dim, num_heads, ffn_multiplier, dropout=dropout)
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, text_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, text, va, mask, enabled=None, valence_scale=1.0, arousal_scale=1.0):
        mask = mask.to(device=text.device, dtype=torch.bool)
        va = va.to(device=text.device, dtype=torch.float32)
        bsz = text.shape[0]
        f_v = self.valence_encoder(va[:, :1]) * float(valence_scale)
        f_a = self.arousal_encoder(va[:, 1:2]) * float(arousal_scale)
        emo = torch.cat([f_v, f_a], dim=1) + self.emo_pos_emb

        if text.shape[1] > 0:
            text_ctx = self.text_ctx_proj(text.float()) * mask.unsqueeze(-1).to(dtype=torch.float32)
            safe_mask = mask.clone()
            safe_mask[~safe_mask.any(dim=1), 0] = True
            safe_kpm = ~safe_mask
            for block in self.blocks:
                emo = block(emo, text_ctx, safe_kpm)

        c_emo = (self.output_projection(self.output_norm(emo)) * self.output_scale).to(text.dtype)
        emo_mask = torch.ones((bsz, self.total_emo_tokens), device=text.device, dtype=torch.bool)
        if enabled is not None:
            en = enabled.to(device=text.device, dtype=torch.bool)
            emo_mask = emo_mask & en[:, None]
            c_emo = c_emo * en.to(dtype=text.dtype)[:, None, None]

        out_text = torch.cat([text, c_emo], dim=1)
        out_mask = torch.cat([mask, emo_mask], dim=1)
        return out_text, out_mask


class JointVAMLP(nn.Module):
    """Encode coupled (valence, arousal) pair jointly into num_tokens embeddings."""

    def __init__(self, hidden_dim, num_tokens=1, num_frequencies=16,
                 mlp_multiplier=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_tokens = num_tokens
        self.num_frequencies = num_frequencies
        if num_frequencies > 0:
            freqs = torch.logspace(math.log10(0.5), math.log10(4.0), num_frequencies) * math.pi
        else:
            freqs = torch.empty(0)
        self.register_buffer("frequencies", freqs, persistent=False)
        in_dim = 2 * (1 + 2 * num_frequencies)
        mlp_dim = hidden_dim * mlp_multiplier
        self.net = nn.Sequential(
            nn.Linear(in_dim, mlp_dim),
            nn.SiLU(),
            nn.LayerNorm(mlp_dim),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, mlp_dim),
            nn.SiLU(),
            nn.LayerNorm(mlp_dim),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, num_tokens * hidden_dim),
        )
        self.slot_embedding = nn.Parameter(torch.empty(1, num_tokens, hidden_dim))
        nn.init.normal_(self.slot_embedding, std=0.02)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def _encode_scalar(self, scalar):
        scalar = scalar.float()
        if self.num_frequencies == 0:
            return scalar
        angles = scalar * self.frequencies.to(device=scalar.device, dtype=scalar.dtype).unsqueeze(0)
        return torch.cat([scalar, torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, va):
        fv = self._encode_scalar(va[:, :1])
        fa = self._encode_scalar(va[:, 1:2])
        features = torch.cat([fv, fa], dim=-1)
        tokens = self.net(features).view(features.shape[0], self.num_tokens, self.hidden_dim)
        return self.output_norm(tokens + self.slot_embedding.to(dtype=tokens.dtype))


class NonIntrusiveJointVAAdapter(nn.Module):
    """Ablation variant: jointly encodes (V, A) into a single (or K) coupled token(s)
    and appends non-intrusively to frozen C_text.
    """

    def __init__(self, text_dim, hidden_dim=512, num_layers=2, num_heads=8,
                 ffn_multiplier=4, dropout=0.1, emotion_num_tokens=1,
                 emotion_num_frequencies=16, emotion_mlp_multiplier=2,
                 emotion_dropout=None, output_scale=1.0):
        super().__init__()
        emotion_dropout = dropout if emotion_dropout is None else emotion_dropout
        self.settings = dict(
            text_dim=text_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            dropout=dropout,
            emotion_num_tokens=emotion_num_tokens,
            emotion_num_frequencies=emotion_num_frequencies,
            emotion_mlp_multiplier=emotion_mlp_multiplier,
            emotion_dropout=emotion_dropout,
            output_scale=output_scale,
        )
        self.text_dim = text_dim
        self.total_emo_tokens = emotion_num_tokens
        self.output_scale = float(output_scale)
        self.joint_encoder = JointVAMLP(
            hidden_dim=hidden_dim,
            num_tokens=emotion_num_tokens,
            num_frequencies=emotion_num_frequencies,
            mlp_multiplier=emotion_mlp_multiplier,
            dropout=emotion_dropout,
        )
        self.emo_pos_emb = nn.Parameter(torch.randn(1, self.total_emo_tokens, hidden_dim) * 0.02)
        self.text_ctx_proj = nn.Linear(text_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            EmotionContextBlock(hidden_dim, num_heads, ffn_multiplier, dropout=dropout)
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, text_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, text, va, mask, enabled=None, valence_scale=1.0, arousal_scale=1.0):
        mask = mask.to(device=text.device, dtype=torch.bool)
        va = va.to(device=text.device, dtype=torch.float32)
        scaled_va = torch.stack([va[:, 0] * float(valence_scale), va[:, 1] * float(arousal_scale)], dim=-1)
        bsz = text.shape[0]
        emo = self.joint_encoder(scaled_va) + self.emo_pos_emb

        if text.shape[1] > 0:
            text_ctx = self.text_ctx_proj(text.float()) * mask.unsqueeze(-1).to(dtype=torch.float32)
            safe_mask = mask.clone()
            safe_mask[~safe_mask.any(dim=1), 0] = True
            safe_kpm = ~safe_mask
            for block in self.blocks:
                emo = block(emo, text_ctx, safe_kpm)

        c_emo = (self.output_projection(self.output_norm(emo)) * self.output_scale).to(text.dtype)
        emo_mask = torch.ones((bsz, self.total_emo_tokens), device=text.device, dtype=torch.bool)
        if enabled is not None:
            en = enabled.to(device=text.device, dtype=torch.bool)
            emo_mask = emo_mask & en[:, None]
            c_emo = c_emo * en.to(dtype=text.dtype)[:, None, None]

        out_text = torch.cat([text, c_emo], dim=1)
        out_mask = torch.cat([mask, emo_mask], dim=1)
        return out_text, out_mask
