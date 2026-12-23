#!/usr/bin/env python3
"""Train V3: Non-Intrusive Decoupled V-A Token Concat + MusicGen-Melody LoRA (Pure CE)."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audiocraft"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/va_v3_lora.json")
    p.add_argument("--output-dir")
    p.add_argument("--epochs", type=int)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-val-batches", type=int, default=0)
    return p.parse_args()


def compute_ce_step(model, adapter, batch, settings, va=None, enabled=None):
    from emusic.engine import predictions
    from emusic.losses import audio_token_cross_entropy

    text, mask = batch["neutral"]
    use_va = batch["va"] if va is None else va
    cond_text, cond_mask = adapter(text, use_va, mask, enabled=enabled)
    output = predictions(model, batch["tokens"], (cond_text, cond_mask), self_wav=batch.get("self_wav"))
    valid = output.mask & batch["valid_mask"]
    return audio_token_cross_entropy(output.logits, batch["tokens"], valid, settings["loss_chunk_size"])


def evaluate_split(model, adapter, loader, cache, settings, device, dtype, max_batches=0):
    import torch
    from emusic.features import prepare_batch
    from emusic.runtime import autocast_context

    adapter.eval()
    model.lm.eval()
    ce_sum = 0.0
    shuf_sum = 0.0
    neu_sum = 0.0
    tok_sum = 0.0
    with torch.no_grad():
        for b_idx, items in enumerate(loader):
            if max_batches and b_idx >= max_batches:
                break
            batch = prepare_batch(items, cache, device, dtype)
            bsz = batch["va"].shape[0]
            shuf_va = torch.roll(batch["va"], shifts=1, dims=0) if bsz > 1 else -batch["va"]
            dis = torch.zeros(bsz, device=device, dtype=torch.bool)
            with autocast_context(device, dtype):
                v_true = compute_ce_step(model, adapter, batch, settings)
                v_shuf = compute_ce_step(model, adapter, batch, settings, va=shuf_va)
                v_neu = compute_ce_step(model, adapter, batch, settings, enabled=dis)
            t = float(v_true["tokens"])
            ce_sum += float(v_true["ce"]) * t
            shuf_sum += float(v_shuf["ce"]) * t
            neu_sum += float(v_neu["ce"]) * t
            tok_sum += t
    denom = max(tok_sum, 1.0)
    ce = ce_sum / denom
    shuf_ce = shuf_sum / denom
    neu_ce = neu_sum / denom
    return {
        "ce": ce,
        "shuffled_va_ce": shuf_ce,
        "neutral_ce": neu_ce,
        "va_gap": shuf_ce - ce,
        "gain_vs_neutral": neu_ce - ce,
        "tokens": int(tok_sum),
    }


def main():
    args = parse_args()
    import torch
    from torch.utils.data import DataLoader
    from emusic.adapter import NonIntrusiveVAAdapter
    from emusic.config import load_config, project_path
    from emusic.data import audio_index, check_audio, condition_audio_index, load_splits, read_annotations, select_rows
    from emusic.engine import collate_rows
    from emusic.features import FeatureCache, prepare_batch
    from emusic.lora import inject_musicgen_lora, lora_parameters, lora_state_dict
    from emusic.runtime import atomic_torch_save, autocast_context, load_musicgen, seed_everything

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    settings = config["training"]
    if args.output_dir:
        settings["output_dir"] = args.output_dir
    if args.epochs is not None:
        settings["epochs"] = args.epochs

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(config["seed"])

    out_dir = project_path(settings["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    def log(msg):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    rows = read_annotations(project_path(config["data"]["csv"]), require_emotional=False)
    splits = load_splits(project_path(config["data"]["splits"]), rows)
    train_rows = select_rows(rows, splits, "train")
    val_rows = select_rows(rows, splits, "val")

    audio_files = audio_index(project_path(config["data"]["audio_dir"]), exclude_suffix="_condition")
    cond_files = condition_audio_index(
        project_path(config["data"]["audio_dir"]),
        condition_dir=project_path(config["data"]["condition_audio_dir"]),
        condition_suffix=config["data"].get("condition_suffix", "_condition"),
    )
    check_audio(train_rows + val_rows, audio_files)
    check_audio(train_rows + val_rows, cond_files, label="condition audio")

    model, dtype = load_musicgen(config, device, training=True)
    lora_cfg = config["lora"]
    replaced = inject_musicgen_lora(
        model,
        r=lora_cfg["r"],
        alpha=lora_cfg["alpha"],
        dropout=lora_cfg["dropout"],
        target_modules=tuple(lora_cfg["target_modules"]),
    )
    adapter = NonIntrusiveVAAdapter(text_dim=model.lm.dim, **config["adapter"]).to(device)

    n_adapter = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    lora_params = list(lora_parameters(model))
    n_lora = sum(p.numel() for p in lora_params)
    log(
        f"V3 NonIntrusiveVAAdapter={n_adapter:,} params | "
        f"LoRA({len(replaced)} layers)={n_lora:,} params | "
        f"total_trainable={n_adapter + n_lora:,} | dtype={dtype}"
    )

    cache = FeatureCache(config, model, audio_files, device, condition_files=cond_files)
    train_loader = DataLoader(
        train_rows, batch_size=settings["batch_size"], shuffle=True,
        num_workers=settings["num_workers"], collate_fn=collate_rows,
    )
    val_loader = DataLoader(
        val_rows, batch_size=settings["batch_size"], shuffle=False,
        num_workers=settings["num_workers"], collate_fn=collate_rows,
    )

    grad_accum = settings["gradient_accumulation"]
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * settings["epochs"]
    warmup_steps = int(settings.get("warmup_steps", 200))

    optimizer = torch.optim.AdamW(
        [
            {"params": list(adapter.parameters()), "lr": settings["lr"]},
            {"params": lora_params, "lr": settings.get("lora_lr", settings["lr"] * 0.5)},
        ],
        weight_decay=settings["weight_decay"],
    )

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    all_trainable = list(adapter.parameters()) + lora_params

    writer = None
    if settings.get("tensorboard", True):
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(out_dir / "tensorboard"))

    best_val_ce = float("inf")
    bad_epochs = 0
    history = []
    global_step = 0
    va_drop = float(settings.get("va_dropout", 0.1))

    for epoch in range(1, settings["epochs"] + 1):
        adapter.train()
        model.lm.eval()
        for m in model.lm.modules():
            if hasattr(m, "lora_A"):
                m.train()

        optimizer.zero_grad(set_to_none=True)
        ep_ce_sum = 0.0
        ep_tok_sum = 0.0
        step_ce = 0.0
        step_tok = 0.0

        for idx, items in enumerate(train_loader, start=1):
            batch = prepare_batch(items, cache, device, dtype)
            bsz = batch["va"].shape[0]
            enabled = (torch.rand(bsz, device=device) >= va_drop) if va_drop > 0 else None
            with autocast_context(device, dtype):
                vals = compute_ce_step(model, adapter, batch, settings, enabled=enabled)
                loss = vals["ce"] / grad_accum
            loss.backward()

            t = float(vals["tokens"])
            c = float(vals["ce"])
            ep_ce_sum += c * t
            ep_tok_sum += t
            step_ce += c * t
            step_tok += t

            if idx % grad_accum == 0 or idx == len(train_loader):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, settings["max_grad_norm"]))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step == 1 or global_step % settings["log_every"] == 0:
                    cur_ce = step_ce / max(step_tok, 1.0)
                    lr_a = optimizer.param_groups[0]["lr"]
                    lr_l = optimizer.param_groups[1]["lr"]
                    log(
                        f"epoch={epoch} step={global_step} ce={cur_ce:.5f} "
                        f"lr_ad={lr_a:.2e} lr_lora={lr_l:.2e} grad_norm={grad_norm:.4f}"
                    )
                    if writer is not None:
                        writer.add_scalar("train/ce", cur_ce, global_step)
                        writer.add_scalar("train/grad_norm", grad_norm, global_step)
                        writer.add_scalar("train/lr_adapter", lr_a, global_step)
                step_ce = 0.0
                step_tok = 0.0

                if args.max_steps and global_step >= args.max_steps:
                    break

        train_ce = ep_ce_sum / max(ep_tok_sum, 1.0)
        val_metrics = evaluate_split(
            model, adapter, val_loader, cache, settings, device, dtype, max_batches=args.max_val_batches
        )
        improved = val_metrics["ce"] < best_val_ce - settings["early_stopping_min_delta"]
        if improved:
            best_val_ce = val_metrics["ce"]
            bad_epochs = 0
        else:
            bad_epochs += 1

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train": {"ce": train_ce, "tokens": int(ep_tok_sum)},
            "val": val_metrics,
            "bad_epochs": bad_epochs,
        }
        history.append(record)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

        if writer is not None:
            writer.add_scalar("val/ce", val_metrics["ce"], epoch)
            writer.add_scalar("val/neutral_ce", val_metrics["neutral_ce"], epoch)
            writer.add_scalar("val/shuffled_va_ce", val_metrics["shuffled_va_ce"], epoch)
            writer.add_scalar("val/va_gap", val_metrics["va_gap"], epoch)

        vce = val_metrics["ce"]
        vneu = val_metrics["neutral_ce"]
        vshuf = val_metrics["shuffled_va_ce"]
        vgap = val_metrics["va_gap"]
        log(
            f"EPOCH {epoch} DONE | tr_ce={train_ce:.4f} | val_ce={vce:.4f} "
            f"val_neu={vneu:.4f} val_shuf={vshuf:.4f} va_gap={vgap:+.4f} bad={bad_epochs}"
        )

        ckpt = {
            "architecture": "non_intrusive_va_lora_v3",
            "epoch": epoch,
            "global_step": global_step,
            "adapter_settings": adapter.settings,
            "adapter": adapter.state_dict(),
            "lora_settings": lora_cfg,
            "lora": lora_state_dict(model),
            "val": val_metrics,
        }
        atomic_torch_save(ckpt, out_dir / "latest.pt")
        if improved:
            atomic_torch_save(ckpt, out_dir / "best.pt")

        if args.max_steps and global_step >= args.max_steps:
            break
        if bad_epochs >= settings["early_stopping_patience"]:
            log(f"Early stopping triggered at epoch {epoch}")
            break

    if writer is not None:
        writer.close()
    log("V3 TRAINING COMPLETE")


if __name__ == "__main__":
    main()
