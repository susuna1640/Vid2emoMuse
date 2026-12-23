"""Lightweight LoRA wrapper for MusicGen Transformer linear layers."""

import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Freeze a base nn.Linear and add a zero-initialized low-rank update."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        if r < 1:
            raise ValueError("LoRA rank r must be >= 1")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        device = base.weight.device
        dtype = torch.float32
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_in = self.dropout(x).to(dtype=self.lora_A.dtype)
        delta = (x_in @ self.lora_A.t()) @ self.lora_B.t()
        return out + (delta * self.scaling).to(dtype=out.dtype)


def inject_musicgen_lora(model, r: int = 8, alpha: float = 16.0, dropout: float = 0.05,
                         target_modules=("out_proj", "linear1", "linear2")):
    """Inject LoRA into MusicGen LM Transformer layers without modifying audiocraft."""
    targets = set(target_modules)
    replaced = []
    for layer_idx, layer in enumerate(model.lm.transformer.layers):
        if "out_proj" in targets and isinstance(layer.self_attn.out_proj, nn.Linear):
            layer.self_attn.out_proj = LoRALinear(layer.self_attn.out_proj, r=r, alpha=alpha, dropout=dropout)
            replaced.append(f"layers.{layer_idx}.self_attn.out_proj")
        if "linear1" in targets and isinstance(layer.linear1, nn.Linear):
            layer.linear1 = LoRALinear(layer.linear1, r=r, alpha=alpha, dropout=dropout)
            replaced.append(f"layers.{layer_idx}.linear1")
        if "linear2" in targets and isinstance(layer.linear2, nn.Linear):
            layer.linear2 = LoRALinear(layer.linear2, r=r, alpha=alpha, dropout=dropout)
            replaced.append(f"layers.{layer_idx}.linear2")
    if not replaced:
        raise RuntimeError(f"No LoRA targets matched in MusicGen LM for {sorted(targets)}")
    return replaced


def lora_parameters(model):
    """Yield all trainable LoRA parameters in the model."""
    for module in model.lm.modules():
        if isinstance(module, LoRALinear):
            yield module.lora_A
            yield module.lora_B


def lora_state_dict(model):
    """Extract only LoRA weights for compact checkpoint storage."""
    state = {}
    for name, module in model.lm.named_modules():
        if isinstance(module, LoRALinear):
            state[f"{name}.lora_A"] = module.lora_A.detach().cpu()
            state[f"{name}.lora_B"] = module.lora_B.detach().cpu()
    return state


def load_lora_state_dict(model, state):
    """Load LoRA weights back into an already-injected model."""
    loaded = 0
    for name, module in model.lm.named_modules():
        if isinstance(module, LoRALinear):
            ka = f"{name}.lora_A"
            kb = f"{name}.lora_B"
            if ka not in state or kb not in state:
                raise KeyError(f"Missing LoRA weights for {name}")
            with torch.no_grad():
                module.lora_A.copy_(state[ka].to(device=module.lora_A.device, dtype=module.lora_A.dtype))
                module.lora_B.copy_(state[kb].to(device=module.lora_B.device, dtype=module.lora_B.dtype))
            loaded += 2
    if loaded != len(state):
        raise RuntimeError(f"LoRA state mismatch: loaded {loaded} tensors, checkpoint had {len(state)}")
