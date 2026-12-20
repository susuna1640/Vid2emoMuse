"""Behavior distillation and decoupled counterfactual VA contrastive losses."""

import torch
import torch.nn.functional as F


def audio_token_cross_entropy(logits, targets, mask, chunk_size=256):
    """Masked token CE for a frozen audio LM without a teacher distribution."""
    if chunk_size < 1:
        raise ValueError("loss chunk size must be positive")
    if logits.shape[:-1] != targets.shape or mask.shape != targets.shape:
        raise ValueError("Logits, targets, and mask have incompatible shapes")
    valid = mask.bool()
    count = int(valid.sum().item())
    if count == 0:
        raise ValueError("No valid audio-token predictions")
    selected_logits = logits[valid]
    selected_targets = targets[valid].long()
    ce = selected_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, count, chunk_size):
        ce = ce + F.cross_entropy(selected_logits[start:start + chunk_size].float(),
                                  selected_targets[start:start + chunk_size], reduction="sum")
    return {"ce": ce / count, "tokens": count}


def distillation_losses(student, teacher, targets, mask, temperature=1.0, chunk_size=256):
    """CE + forward KL(teacher || student); exclude invalid/NaN pattern positions.

    Inputs: logits [B, K, T, vocabulary], targets/mask [B, K, T]. AudioCraft has
    already shifted/re-aligned predictions. Never shift these tensors again.
    """
    if temperature <= 0 or chunk_size < 1:
        raise ValueError("temperature and loss chunk size must be positive")
    if student.shape != teacher.shape or student.shape[:-1] != targets.shape or mask.shape != targets.shape:
        raise ValueError("Student, teacher, targets and mask have incompatible shapes")
    valid = mask.bool()
    count = int(valid.sum().item())
    if count == 0:
        raise ValueError("No valid audio-token predictions")
    student_valid = student[valid]
    teacher_valid = teacher.detach()[valid]
    target_valid = targets[valid].long()
    ce = student_valid.new_zeros((), dtype=torch.float32)
    kl = ce.clone()
    for start in range(0, count, chunk_size):
        s = student_valid[start:start + chunk_size].float()
        t = teacher_valid[start:start + chunk_size].float()
        ce = ce + F.cross_entropy(s, target_valid[start:start + chunk_size], reduction="sum")
        log_p = F.log_softmax(t / temperature, dim=-1)
        log_q = F.log_softmax(s / temperature, dim=-1)
        kl = kl + F.kl_div(log_q, log_p, log_target=True, reduction="sum") * temperature ** 2
    return {"ce": ce / count, "kl": kl / count, "tokens": count}


def _sample_far_scalar(values, min_delta, deterministic=False, generator=None):
    """Sample a counterfactual scalar in [-1, 1] at distance >= min_delta from values."""
    if not 0 < min_delta <= 1.0:
        raise ValueError("min_delta must be in (0, 1]")
    values = values.float()
    if deterministic:
        return torch.where(values >= 0, torch.full_like(values, -1.0), torch.full_like(values, 1.0))

    left_hi = values - min_delta
    right_lo = values + min_delta
    left_len = (left_hi - (-1.0)).clamp_min(0.0)
    right_len = (1.0 - right_lo).clamp_min(0.0)
    total_len = (left_len + right_len).clamp_min(1e-6)
    u = torch.rand(values.shape, device=values.device, dtype=values.dtype, generator=generator)
    offset = u * total_len
    in_left = offset <= left_len
    sampled = torch.where(in_left, -1.0 + offset, right_lo + (offset - left_len))
    return sampled.clamp(-1.0, 1.0)


def sample_counterfactual_va(va, min_delta=0.5, mode="decoupled",
                             deterministic=False, generator=None):
    """Construct counterfactual VA pairs by perturbing valence and/or arousal.

    Modes:
      - ``"decoupled"``: for each sample, randomly perturb ONLY valence (0) or ONLY arousal (1).
      - ``"valence"``: perturb ONLY valence, keeping arousal identical.
      - ``"arousal"``: perturb ONLY arousal, keeping valence identical.
      - ``"both"``: perturb both valence and arousal.

    Returns ``(cf_va, perturbed_dim)`` where ``perturbed_dim`` encodes 0=valence, 1=arousal, 2=both.
    """
    if va.ndim != 2 or va.shape[-1] != 2:
        raise ValueError("Expected va of shape [batch, 2]")
    if mode not in {"decoupled", "valence", "arousal", "both"}:
        raise ValueError(f"Unsupported counterfactual VA mode: {mode!r}")
    batch = va.shape[0]
    cf_va = va.clone().float()
    if mode == "valence":
        cf_va[:, 0] = _sample_far_scalar(cf_va[:, 0], min_delta, deterministic, generator)
        perturbed = torch.zeros(batch, dtype=torch.long, device=va.device)
    elif mode == "arousal":
        cf_va[:, 1] = _sample_far_scalar(cf_va[:, 1], min_delta, deterministic, generator)
        perturbed = torch.ones(batch, dtype=torch.long, device=va.device)
    elif mode == "both":
        cf_va[:, 0] = _sample_far_scalar(cf_va[:, 0], min_delta, deterministic, generator)
        cf_va[:, 1] = _sample_far_scalar(cf_va[:, 1], min_delta, deterministic, generator)
        perturbed = torch.full((batch,), 2, dtype=torch.long, device=va.device)
    else:
        if deterministic:
            perturbed = torch.arange(batch, dtype=torch.long, device=va.device) % 2
        else:
            perturbed = torch.randint(0, 2, (batch,), device=va.device, generator=generator)
        new_v = _sample_far_scalar(cf_va[:, 0], min_delta, deterministic, generator)
        new_a = _sample_far_scalar(cf_va[:, 1], min_delta, deterministic, generator)
        cf_va[:, 0] = torch.where(perturbed == 0, new_v, cf_va[:, 0])
        cf_va[:, 1] = torch.where(perturbed == 1, new_a, cf_va[:, 1])
    return cf_va.to(dtype=va.dtype), perturbed


def counterfactual_contrastive_loss(pos_ce, neg_ce, margin=0.05,
                                    loss_type="margin", beta=10.0):
    """Contrastive loss encouraging true-VA CE to stay below counterfactual-VA CE.

    Both ``pos_ce`` and ``neg_ce`` retain gradients so the objective genuinely
    separates true and counterfactual emotions, while the bounded margin hinge
    shuts off repulsion completely once ``neg_ce - pos_ce >= margin`` to protect
    audio fidelity.
    """
    if margin <= 0:
        raise ValueError("Counterfactual margin must be positive")
    if beta <= 0:
        raise ValueError("Counterfactual beta must be positive")
    if loss_type not in {"margin", "dpo"}:
        raise ValueError(f"Unsupported counterfactual loss_type: {loss_type!r}")
    gap = neg_ce.float() - pos_ce.float()
    if loss_type == "margin":
        cf_loss = F.relu(margin - gap)
    else:
        cf_loss = F.softplus(-beta * gap) / beta
    return {
        "cf_loss": cf_loss,
        "gap": gap,
        "margin_satisfied": (gap >= margin).to(dtype=torch.float32),
    }
