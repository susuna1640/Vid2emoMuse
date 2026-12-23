"""Training helpers shared with held-out evaluation."""

import random

import torch
import torch.distributed as dist

from .bridge import mert_alignment_loss
from .features import prepare_batch
from .losses import (
    audio_token_cross_entropy,
    counterfactual_contrastive_loss,
    distillation_losses,
    sample_counterfactual_va,
)
from .runtime import autocast_context


def collate_rows(batch):
    return batch


def predictions(model, tokens, condition, return_hidden=False, self_wav=None):
    conditions = {"description": condition}
    if self_wav is not None:
        conditions["self_wav"] = self_wav
    return model.lm.compute_predictions(tokens, [], conditions,
                                        return_hidden=return_hidden)


def student_losses(model, adapter, batch, teacher, settings, va=None, use_adapter=True):
    text, mask = batch["neutral"]
    if use_adapter:
        text = adapter(text, batch["va"] if va is None else va, mask)
    output = predictions(model, batch["tokens"], (text, mask), self_wav=batch.get("self_wav"))
    valid = output.mask & teacher.mask & batch["valid_mask"]
    values = distillation_losses(output.logits, teacher.logits, batch["tokens"], valid,
                                 settings["temperature"], settings["loss_chunk_size"])
    values["loss"] = values["ce"] + settings["lambda_kd"] * values["kl"]
    return values


def student_ce_losses(model, adapter, batch, settings, va=None, use_adapter=True):
    """Train/evaluate the VA adapter from real-audio token CE only.

    This deliberately has no teacher input and never accesses the emotional
    caption.  It is the Experiment 2 CE-only baseline, rather than merely a
    zero-weighted KD run that still performs emotional-teacher inference.
    """
    text, mask = batch["neutral"]
    if use_adapter:
        text = adapter(text, batch["va"] if va is None else va, mask)
    output = predictions(model, batch["tokens"], (text, mask), self_wav=batch.get("self_wav"))
    valid = output.mask & batch["valid_mask"]
    values = audio_token_cross_entropy(output.logits, batch["tokens"], valid,
                                       settings["loss_chunk_size"])
    values["kl"] = values["ce"].new_zeros(())
    values["loss"] = values["ce"]
    return values


def bridge_losses(model, bridge, normalizer, batch, settings):
    """Calibrate bridge against MERT features using frozen emotional-caption states."""
    with torch.no_grad():
        output = predictions(model, batch["tokens"], batch["emotional"], return_hidden=True)
    if output.hidden is None:
        raise RuntimeError("MusicGen did not return hidden states for bridge calibration")
    valid = output.mask & batch["valid_mask"]
    predicted, window_mask = bridge(output.hidden.detach(), valid, batch["valid_steps"],
                                    batch["valid_seconds"], return_mask=True)
    targets = normalizer(batch["mert"])
    values = mert_alignment_loss(predicted, targets, window_mask & batch["mert_mask"],
                                 settings["smooth_l1_weight"], settings["cosine_weight"])
    values["mert_loss"] = values["loss"]
    return values


def student_mert_losses(model, adapter, bridge, batch, settings):
    """Train the VA adapter with GT token CE and teacher MERT-space distillation."""
    with torch.no_grad():
        teacher = predictions(model, batch["tokens"], batch["emotional"], return_hidden=True)
    if teacher.hidden is None:
        raise RuntimeError("MusicGen did not return hidden states for teacher MERT distillation")
    text, mask = batch["neutral"]
    text = adapter(text, batch["va"], mask)
    student = predictions(model, batch["tokens"], (text, mask), return_hidden=True)
    if student.hidden is None:
        raise RuntimeError("MusicGen did not return hidden states for MERT alignment")
    valid = student.mask & teacher.mask & batch["valid_mask"]
    ce_values = audio_token_cross_entropy(student.logits, batch["tokens"], valid,
                                          settings["loss_chunk_size"])
    with torch.no_grad():
        teacher_projection, teacher_window_mask = bridge(
            teacher.hidden, valid, batch["valid_steps"], batch["valid_seconds"], return_mask=True,
        )
    student_projection, student_window_mask = bridge(
        student.hidden, valid, batch["valid_steps"], batch["valid_seconds"], return_mask=True,
    )
    mert_values = mert_alignment_loss(
        student_projection, teacher_projection.detach(), teacher_window_mask & student_window_mask,
        settings["smooth_l1_weight"], settings["cosine_weight"],
    )
    loss = ce_values["ce"] + settings["lambda_mert"] * mert_values["loss"]
    return {
        "loss": loss,
        "ce": ce_values["ce"],
        "mert_teacher": mert_values["loss"],
        "smooth_l1": mert_values["smooth_l1"],
        "cosine": mert_values["cosine"],
        "tokens": ce_values["tokens"],
        "windows": mert_values["windows"],
    }


def student_direct_mert_losses(model, adapter, bridge, normalizer, batch, settings):
    """Jointly train the VA adapter and an uncalibrated Bridge against real-audio MERT.

    This is deliberately separate from ``student_mert_losses``: it neither reads
    the emotional caption nor invokes the teacher branch.  The MERT target is
    normalised with train-split statistics fitted before optimisation.
    """
    text, mask = batch["neutral"]
    text = adapter(text, batch["va"], mask)
    student = predictions(model, batch["tokens"], (text, mask), return_hidden=True)
    if student.hidden is None:
        raise RuntimeError("MusicGen did not return hidden states for direct GT-MERT alignment")
    valid = student.mask & batch["valid_mask"]
    ce_values = audio_token_cross_entropy(student.logits, batch["tokens"], valid,
                                          settings["loss_chunk_size"])
    student_projection, student_window_mask = bridge(
        student.hidden, valid, batch["valid_steps"], batch["valid_seconds"], return_mask=True,
    )
    mert_values = mert_alignment_loss(
        student_projection, normalizer(batch["mert"]), student_window_mask & batch["mert_mask"],
        settings["smooth_l1_weight"], settings["cosine_weight"],
    )
    loss = ce_values["ce"] + settings["lambda_mert"] * mert_values["loss"]
    return {
        "loss": loss,
        "ce": ce_values["ce"],
        "mert_gt": mert_values["loss"],
        "smooth_l1": mert_values["smooth_l1"],
        "cosine": mert_values["cosine"],
        "tokens": ce_values["tokens"],
        "windows": mert_values["windows"],
    }


def reduce_metrics(sums, device):
    packed = torch.tensor([sums[key] for key in ("ce", "kl", "loss", "tokens")],
                          device=device, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed)
    values = packed.cpu().tolist()
    if values[3] <= 0:
        raise ValueError("Evaluation contained no valid audio tokens")
    if not bool(torch.isfinite(packed).all()):
        raise RuntimeError("Non-finite evaluation metrics; do not select a checkpoint from this run")
    return {"ce": values[0] / values[3], "kl": values[1] / values[3],
            "loss": values[2] / values[3], "tokens": int(values[3])}


def accumulate(sums, values):
    n = values["tokens"]
    for key in ("ce", "kl", "loss"):
        sums[key] += float(values[key].detach()) * n
    sums["tokens"] += n


def empty_sums():
    return {key: 0.0 for key in ("ce", "kl", "loss", "tokens")}


def empty_mert_sums(include_ce=True, mert_key="mert_loss"):
    """Sufficient statistics for losses with different token/window denominators."""
    sums = {mert_key: 0.0, "smooth_l1": 0.0, "cosine": 0.0, "windows": 0.0}
    if include_ce:
        sums.update({"ce": 0.0, "tokens": 0.0})
    return sums


def accumulate_mert(sums, values, include_ce=True, mert_key="mert_loss"):
    windows = values["windows"]
    for key in (mert_key, "smooth_l1", "cosine"):
        sums[key] += float(values[key].detach()) * windows
    sums["windows"] += windows
    if include_ce:
        tokens = values["tokens"]
        sums["ce"] += float(values["ce"].detach()) * tokens
        sums["tokens"] += tokens


def reduce_mert_metrics(sums, device, lambda_mert=0.0, include_ce=True, mert_key="mert_loss"):
    keys = [mert_key, "smooth_l1", "cosine", "windows"]
    if include_ce:
        keys.extend(["ce", "tokens"])
    packed = torch.tensor([sums[key] for key in keys], device=device, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed)
    values = dict(zip(keys, packed.cpu().tolist()))
    if values["windows"] <= 0 or (include_ce and values["tokens"] <= 0):
        raise ValueError("MERT evaluation contained no valid features or audio tokens")
    if not bool(torch.isfinite(packed).all()):
        raise RuntimeError("Non-finite MERT metrics; do not select a checkpoint from this run")
    result = {
        mert_key: values[mert_key] / values["windows"],
        "smooth_l1": values["smooth_l1"] / values["windows"],
        "cosine": values["cosine"] / values["windows"],
        "windows": int(values["windows"]),
    }
    if include_ce:
        result["ce"] = values["ce"] / values["tokens"]
        result["tokens"] = int(values["tokens"])
        result["loss"] = result["ce"] + lambda_mert * result[mert_key]
    else:
        result["loss"] = result[mert_key]
    return result


@torch.no_grad()
def evaluate(model, adapter, loader, cache, device, dtype, config, all_rows=None):
    adapter.eval()
    modes = ["student"] if all_rows is None else ["student", "neutral", "shuffled_va"]
    totals = {mode: empty_sums() for mode in modes}
    shuffled = {}
    if all_rows is not None:
        values = [(row["valence_norm"], row["arousal_norm"]) for row in all_rows]
        # A nonzero rotation is a permutation without retaining a song's own row.
        offset = random.Random(config["seed"]).randrange(1, len(values)) if len(values) > 1 else 0
        values = values[offset:] + values[:offset]
        shuffled = {row["song_id"]: va for row, va in zip(all_rows, values)}
    ce_only = config["training"]["lambda_kd"] == 0
    for rows in loader:
        batch = prepare_batch(rows, cache, device, dtype)
        with autocast_context(device, dtype):
            teacher = None if ce_only else predictions(model, batch["tokens"], batch["emotional"], self_wav=batch.get("self_wav"))
            for mode in modes:
                va = torch.tensor([shuffled[row["song_id"]] for row in rows], device=device) if mode == "shuffled_va" else None
                if ce_only:
                    values = student_ce_losses(model, adapter, batch, config["training"], va,
                                               use_adapter=mode != "neutral")
                else:
                    values = student_losses(model, adapter, batch, teacher, config["training"], va,
                                            use_adapter=mode != "neutral")
                accumulate(totals[mode], values)
    return {mode: reduce_metrics(totals[mode], device) for mode in modes}


def student_counterfactual_losses(model, adapter, batch, settings, cf_va=None,
                                  generator=None):
    """Train the VA adapter with real-audio CE + decoupled counterfactual VA contrast.

    Requires neither MERT nor emotional captions: each sample compares standard
    real-audio CE under its true ``(v, a)`` against a single-dimension
    counterfactual ``(v_neg, a)`` or ``(v, a_neg)``.
    """
    text, mask = batch["neutral"]
    pos_text = adapter(text, batch["va"], mask)
    pos_out = predictions(model, batch["tokens"], (pos_text, mask), self_wav=batch.get("self_wav"))
    pos_valid = pos_out.mask & batch["valid_mask"]
    pos_values = audio_token_cross_entropy(pos_out.logits, batch["tokens"], pos_valid,
                                           settings["loss_chunk_size"])
    pos_ce = pos_values["ce"]
    lambda_cf = float(settings["lambda_cf"])
    if lambda_cf == 0.0 and cf_va is None:
        zero = pos_ce.new_zeros(())
        return {
            "ce": pos_ce,
            "neg_ce": pos_ce.detach(),
            "cf_loss": zero,
            "gap": zero,
            "margin_satisfied": zero,
            "loss": pos_ce,
            "tokens": pos_values["tokens"],
        }
    if cf_va is None:
        neg_va, _ = sample_counterfactual_va(
            batch["va"],
            min_delta=settings["cf_min_delta"],
            mode=settings.get("cf_mode", "decoupled"),
            deterministic=False,
            generator=generator,
        )
    else:
        neg_va = cf_va.to(device=batch["va"].device, dtype=batch["va"].dtype)
    neg_text = adapter(text, neg_va, mask)
    neg_out = predictions(model, batch["tokens"], (neg_text, mask), self_wav=batch.get("self_wav"))
    neg_valid = neg_out.mask & batch["valid_mask"]
    neg_values = audio_token_cross_entropy(neg_out.logits, batch["tokens"], neg_valid,
                                           settings["loss_chunk_size"])
    neg_ce = neg_values["ce"]
    cf_values = counterfactual_contrastive_loss(
        pos_ce,
        neg_ce,
        margin=settings["cf_margin"],
        loss_type=settings.get("cf_loss_type", "margin"),
        beta=settings.get("cf_beta", 10.0),
    )
    loss = pos_ce + lambda_cf * cf_values["cf_loss"]
    return {
        "ce": pos_ce,
        "neg_ce": neg_ce,
        "cf_loss": cf_values["cf_loss"],
        "gap": cf_values["gap"],
        "margin_satisfied": cf_values["margin_satisfied"],
        "loss": loss,
        "tokens": pos_values["tokens"],
    }


def empty_cf_sums():
    return {
        key: 0.0
        for key in ("ce", "neg_ce", "cf_loss", "gap", "margin_satisfied", "loss", "tokens")
    }


def accumulate_cf(sums, values):
    n = values["tokens"]
    for key in ("ce", "neg_ce", "cf_loss", "gap", "margin_satisfied", "loss"):
        sums[key] += float(values[key].detach()) * n
    sums["tokens"] += n


def reduce_cf_metrics(sums, device):
    keys = ("ce", "neg_ce", "cf_loss", "gap", "margin_satisfied", "loss", "tokens")
    packed = torch.tensor([sums[key] for key in keys], device=device, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed)
    values = dict(zip(keys, packed.cpu().tolist()))
    if values["tokens"] <= 0:
        raise ValueError("Counterfactual evaluation contained no valid audio tokens")
    if not bool(torch.isfinite(packed).all()):
        raise RuntimeError("Non-finite counterfactual metrics; do not select a checkpoint from this run")
    total = values["tokens"]
    return {
        "ce": values["ce"] / total,
        "neg_ce": values["neg_ce"] / total,
        "cf_loss": values["cf_loss"] / total,
        "gap": values["gap"] / total,
        "margin_satisfied": values["margin_satisfied"] / total,
        "loss": values["loss"] / total,
        "tokens": int(total),
    }


@torch.no_grad()
def evaluate_counterfactual(model, adapter, loader, cache, device, dtype, config, all_rows=None, max_batches=0):
    """Deterministic evaluation measuring real-audio CE and separate V / A counterfactual gaps."""
    adapter.eval()
    settings = config["cf_training"]
    lambda_cf = float(settings["lambda_cf"])
    margin = float(settings["cf_margin"])
    loss_type = settings.get("cf_loss_type", "margin")
    beta = float(settings.get("cf_beta", 10.0))

    stat_keys = (
        "ce", "cf_valence_ce", "cf_arousal_ce",
        "cf_valence_loss", "cf_arousal_loss",
        "valence_gap", "arousal_gap", "tokens",
    )
    sums = {key: 0.0 for key in stat_keys}
    extra_modes = {}
    shuffled = {}
    if all_rows is not None:
        extra_modes = {"neutral": empty_sums(), "shuffled_va": empty_sums()}
        values = [(row["valence_norm"], row["arousal_norm"]) for row in all_rows]
        offset = random.Random(config["seed"]).randrange(1, len(values)) if len(values) > 1 else 0
        values = values[offset:] + values[:offset]
        shuffled = {row["song_id"]: va for row, va in zip(all_rows, values)}

    for batch_idx, rows in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        batch = prepare_batch(rows, cache, device, dtype)
        cf_v, _ = sample_counterfactual_va(batch["va"], min_delta=settings["cf_min_delta"],
                                           mode="valence", deterministic=True)
        cf_a, _ = sample_counterfactual_va(batch["va"], min_delta=settings["cf_min_delta"],
                                           mode="arousal", deterministic=True)
        with autocast_context(device, dtype):
            pos = student_ce_losses(model, adapter, batch, settings, use_adapter=True)
            neg_v = student_ce_losses(model, adapter, batch, settings, va=cf_v, use_adapter=True)
            neg_a = student_ce_losses(model, adapter, batch, settings, va=cf_a, use_adapter=True)
            cf_v_res = counterfactual_contrastive_loss(pos["ce"], neg_v["ce"], margin=margin,
                                                       loss_type=loss_type, beta=beta)
            cf_a_res = counterfactual_contrastive_loss(pos["ce"], neg_a["ce"], margin=margin,
                                                       loss_type=loss_type, beta=beta)
            n = pos["tokens"]
            sums["ce"] += float(pos["ce"]) * n
            sums["cf_valence_ce"] += float(neg_v["ce"]) * n
            sums["cf_arousal_ce"] += float(neg_a["ce"]) * n
            sums["cf_valence_loss"] += float(cf_v_res["cf_loss"]) * n
            sums["cf_arousal_loss"] += float(cf_a_res["cf_loss"]) * n
            sums["valence_gap"] += float(cf_v_res["gap"]) * n
            sums["arousal_gap"] += float(cf_a_res["gap"]) * n
            sums["tokens"] += n

            if all_rows is not None:
                neutral = student_ce_losses(model, adapter, batch, settings, use_adapter=False)
                accumulate(extra_modes["neutral"], neutral)
                shuf_va = torch.tensor([shuffled[row["song_id"]] for row in rows], device=device)
                shuf = student_ce_losses(model, adapter, batch, settings, va=shuf_va, use_adapter=True)
                accumulate(extra_modes["shuffled_va"], shuf)

    packed = torch.tensor([sums[key] for key in stat_keys], device=device, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed)
    reduced = dict(zip(stat_keys, packed.cpu().tolist()))
    if reduced["tokens"] <= 0:
        raise ValueError("Counterfactual evaluation contained no valid audio tokens")
    if not bool(torch.isfinite(packed).all()):
        raise RuntimeError("Non-finite counterfactual evaluation metrics")
    total = reduced["tokens"]
    ce = reduced["ce"] / total
    cf_v_loss = reduced["cf_valence_loss"] / total
    cf_a_loss = reduced["cf_arousal_loss"] / total
    cf_loss = 0.5 * (cf_v_loss + cf_a_loss)
    student_report = {
        "ce": ce,
        "cf_valence_ce": reduced["cf_valence_ce"] / total,
        "cf_arousal_ce": reduced["cf_arousal_ce"] / total,
        "valence_gap": reduced["valence_gap"] / total,
        "arousal_gap": reduced["arousal_gap"] / total,
        "cf_loss": cf_loss,
        "loss": ce + lambda_cf * cf_loss,
        "tokens": int(total),
    }
    result = {"student": student_report}
    for mode, mode_sums in extra_modes.items():
        result[mode] = reduce_metrics(mode_sums, device)
    return result
