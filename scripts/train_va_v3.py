#!/usr/bin/env python3
"""Train V3 & Ablations: Non-Intrusive Decoupled V-A Token Concat + MusicGen-Melody LoRA (Pure CE)."""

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
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def build_adapter(config, text_dim, device):
    from emusic.adapter import (
        NonIntrusiveJointVAAdapter,
        NonIntrusiveVAAdapter,
        VATextAdapter,
    )

    abl = config.get("ablation", {})
    if not abl.get("use_va_adapter", True):
        return None
    mode = abl.get("adapter_mode", "non_intrusive")
    cfg = dict(config.get("adapter", {}))
    if mode == "non_intrusive":
        return NonIntrusiveVAAdapter(text_dim=text_dim, **cfg).to(device)
    if mode == "non_intrusive_joint":
        return NonIntrusiveJointVAAdapter(text_dim=text_dim, **cfg).to(device)
    if mode == "intrusive":
        return VATextAdapter(text_dim=text_dim, **cfg).to(device)
    raise ValueError(f"Unknown adapter_mode: {mode}")


def compute_ce_step(model, adapter, batch, settings, use_rhythm=True, va=None, enabled=None):
    from emusic.engine import predictions
    from emusic.losses import audio_token_cross_entropy

    text, mask = batch["neutral"]
    if adapter is not None:
        use_va = batch["va"] if va is None else va
        out = adapter(text, use_va, mask, enabled=enabled)
        if isinstance(out, tuple):
            cond_text, cond_mask = out
        else:
            cond_text, cond_mask = out, mask
    else:
        cond_text, cond_mask = text, mask
    self_wav = batch.get("self_wav")
    if not use_rhythm and self_wav is not None:
        import torch
        self_wav = (torch.zeros_like(self_wav[0]), torch.zeros_like(self_wav[1]))
    output = predictions(model, batch["tokens"], (cond_text, cond_mask), self_wav=self_wav)
    valid = output.mask & batch["valid_mask"]
    return audio_token_cross_entropy(output.logits, batch["tokens"], valid, settings["loss_chunk_size"])


def evaluate_split(model, adapter, loader, cache, settings, device, dtype, use_rhythm=True, max_batches=0):
    import torch
    from emusic.features import prepare_batch
    from emusic.runtime import autocast_context

    if adapter is not None:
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
                v_true = compute_ce_step(model, adapter, batch, settings, use_rhythm=use_rhythm)
                if adapter is not None:
                    v_shuf = compute_ce_step(model, adapter, batch, settings, use_rhythm=use_rhythm, va=shuf_va)
                    v_neu = compute_ce_step(model, adapter, batch, settings, use_rhythm=use_rhythm, enabled=dis)
                else:
                    v_shuf = v_true
                    v_neu = v_true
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
    from emusic.config import project_path
    from emusic.data import audio_index, check_audio, condition_audio_index, load_splits, read_annotations, select_rows
    from emusic.engine import collate_rows
    from emusic.features import FeatureCache, prepare_batch
    from emusic.lora import inject_musicgen_lora, load_lora_state_dict, lora_parameters, lora_state_dict
    from emusic.runtime import atomic_torch_save, autocast_context, load_musicgen, seed_everything

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    settings = config["training"]
    if args.output_dir:
        settings["output_dir"] = args.output_dir
    if args.epochs is not None:
        settings["epochs"] = args.epochs

    abl = {
        "use_va_adapter": True,
        "use_lora": True,
        "use_rhythm": True,
        "adapter_mode": "non_intrusive",
    }
    abl.update(config.get("ablation", {}))
    use_va_adapter = bool(abl["use_va_adapter"])
    use_lora = bool(abl["use_lora"])
    use_rhythm = bool(abl["use_rhythm"])
    adapter_mode = str(abl["adapter_mode"])

    if not use_va_adapter and not use_lora:
        raise ValueError("At least one of use_va_adapter or use_lora must be True")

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
    lora_cfg = config.get("lora") if use_lora else None
    replaced = []
    if use_lora:
        replaced = inject_musicgen_lora(
            model,
            r=lora_cfg["r"],
            alpha=lora_cfg["alpha"],
            dropout=lora_cfg["dropout"],
            target_modules=tuple(lora_cfg["target_modules"]),
        )
    adapter = build_adapter(config, model.lm.dim, device)

    adapter_params = list(adapter.parameters()) if adapter is not None else []
    lora_params = list(lora_parameters(model)) if use_lora else []
    n_adapter = sum(p.numel() for p in adapter_params if p.requires_grad)
    n_lora = sum(p.numel() for p in lora_params)
    log(
        f"Mode={adapter_mode} | use_va={use_va_adapter} use_lora={use_lora} use_rhythm={use_rhythm} | "
        f"Adapter={n_adapter:,} params | LoRA({len(replaced)} layers)={n_lora:,} params | "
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

    param_groups = []
    if adapter_params:
        param_groups.append({"name": "adapter", "params": adapter_params, "lr": settings["lr"]})
    if lora_params:
        param_groups.append({"name": "lora", "params": lora_params, "lr": settings.get("lora_lr", settings["lr"] * 0.5)})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=settings["weight_decay"])

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    all_trainable = adapter_params + lora_params

    writer = None
    if settings.get("tensorboard", True):
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(out_dir / "tensorboard"))

    start_epoch = 1
    best_val_ce = float("inf")
    bad_epochs = 0
    history = []
    global_step = 0
    va_drop = float(settings.get("va_dropout", 0.1))

    latest_path = out_dir / "latest.pt"
    if not args.no_resume and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location="cpu")
        if adapter is not None and ckpt.get("adapter") is not None:
            adapter.load_state_dict(ckpt["adapter"])
        if use_lora and ckpt.get("lora") is not None:
            load_lora_state_dict(model, ckpt["lora"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val_ce = float(ckpt.get("best_val_ce", float("inf")))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        hist_path = out_dir / "history.json"
        if hist_path.is_file():
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        log(f"RESUMED from {latest_path} at epoch={start_epoch} global_step={global_step} best_val_ce={best_val_ce:.4f}")
        if start_epoch > settings["epochs"] or bad_epochs >= settings["early_stopping_patience"]:
            log("Already finished according to checkpoint state; exiting cleanly.")
            if writer is not None:
                writer.close()
            return

    for epoch in range(start_epoch, settings["epochs"] + 1):
        seed_everything(config["seed"] + epoch)
        if adapter is not None:
            adapter.train()
        model.lm.eval()
        if use_lora:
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
            enabled = (torch.rand(bsz, device=device) >= va_drop) if (use_va_adapter and va_drop > 0) else None
            with autocast_context(device, dtype):
                vals = compute_ce_step(model, adapter, batch, settings, use_rhythm=use_rhythm, enabled=enabled)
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
                    lr_parts = " ".join(f"lr_{g['name']}={g['lr']:.2e}" for g in optimizer.param_groups)
                    log(f"epoch={epoch} step={global_step} ce={cur_ce:.5f} {lr_parts} grad_norm={grad_norm:.4f}")
                    if writer is not None:
                        writer.add_scalar("train/ce", cur_ce, global_step)
                        writer.add_scalar("train/grad_norm", grad_norm, global_step)
                step_ce = 0.0
                step_tok = 0.0

                if args.max_steps and global_step >= args.max_steps:
                    break

        train_ce = ep_ce_sum / max(ep_tok_sum, 1.0)
        val_metrics = evaluate_split(
            model, adapter, val_loader, cache, settings, device, dtype,
            use_rhythm=use_rhythm, max_batches=args.max_val_batches,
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

        best_ckpt = {
            "architecture": f"v3_{adapter_mode}",
            "ablation": abl,
            "epoch": epoch,
            "global_step": global_step,
            "adapter_settings": adapter.settings if adapter is not None else None,
            "adapter": adapter.state_dict() if adapter is not None else None,
            "lora_settings": lora_cfg,
            "lora": lora_state_dict(model) if use_lora else None,
            "val": val_metrics,
            "best_val_ce": best_val_ce,
            "bad_epochs": bad_epochs,
        }
        latest_ckpt = dict(best_ckpt)
        latest_ckpt["optimizer"] = optimizer.state_dict()
        latest_ckpt["scheduler"] = scheduler.state_dict()
        atomic_torch_save(latest_ckpt, latest_path)
        if improved:
            atomic_torch_save(best_ckpt, out_dir / "best.pt")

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
