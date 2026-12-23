#!/usr/bin/env python3
"""Train the decoupled VA adapter with real-audio CE + counterfactual VA contrast."""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/va_cf.json")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lambda-cf", type=float)
    parser.add_argument("--cf-margin", type=float)
    parser.add_argument("--cf-min-delta", type=float)
    parser.add_argument("--cf-mode", choices=["decoupled", "valence", "arousal", "both"])
    parser.add_argument("--cf-loss-type", choices=["margin", "dpo"])
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    return parser.parse_args()


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler

    from emusic import CF_ADAPTER_OBJECTIVE, CF_ARCHITECTURE
    from emusic.adapter import VATextAdapter
    from emusic.config import load_config, project_path
    from emusic.data import audio_index, check_audio, condition_audio_index, load_splits, read_annotations, select_rows
    from emusic.engine import (
        accumulate_cf,
        collate_rows,
        empty_cf_sums,
        evaluate_counterfactual,
        reduce_cf_metrics,
        student_counterfactual_losses,
    )
    from emusic.features import FeatureCache, prepare_batch
    from emusic.monitoring import should_early_stop, update_early_stopping
    from emusic.runtime import atomic_torch_save, autocast_context, load_musicgen, seed_everything

    config = load_config(args.config)
    settings = config["cf_training"]
    if args.output_dir:
        settings["output_dir"] = args.output_dir
    if args.epochs is not None:
        settings["epochs"] = args.epochs
    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size
    if args.lr is not None:
        settings["lr"] = args.lr
    if args.lambda_cf is not None:
        settings["lambda_cf"] = args.lambda_cf
    if args.cf_margin is not None:
        settings["cf_margin"] = args.cf_margin
    if args.cf_min_delta is not None:
        settings["cf_min_delta"] = args.cf_min_delta
    if args.cf_mode is not None:
        settings["cf_mode"] = args.cf_mode
    if args.cf_loss_type is not None:
        settings["cf_loss_type"] = args.cf_loss_type

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    writer = None
    try:
        seed_everything(config["seed"] + rank)
        rows = read_annotations(project_path(config["data"]["csv"]), require_emotional=False)
        splits = load_splits(project_path(config["data"]["splits"]), rows)
        cond_suffix = config["data"].get("condition_suffix", "_condition")
        files = audio_index(project_path(config["data"]["audio_dir"]), exclude_suffix=cond_suffix)
        check_audio(rows, files, label="target audio")
        output_dir = project_path(settings["output_dir"])
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
        if world > 1:
            dist.barrier()

        def log(message):
            if rank == 0:
                line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
                print(line, flush=True)
                with (output_dir / "train.log").open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")

        model, dtype = load_musicgen(config, device, training=not args.evaluate_only)
        condition_files = None
        if "self_wav" in model.lm.condition_provider.conditioners:
            cond_dir = config["data"].get("condition_audio_dir")
            condition_files = condition_audio_index(
                project_path(config["data"]["audio_dir"]),
                condition_dir=project_path(cond_dir) if cond_dir else None,
                condition_suffix=cond_suffix,
            )
            check_audio(rows, condition_files, label="condition/melody audio")
        cache = FeatureCache(config, model, files, device, condition_files=condition_files)
        adapter = VATextAdapter(text_dim=model.lm.dim, **config["adapter"]).to(device)
        optimizer = torch.optim.AdamW(
            adapter.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"],
        )
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and dtype == torch.float16)

        start_epoch, global_step, best, bad_epochs, history = 0, 0, float("inf"), 0, []
        checkpoint_path = project_path(args.checkpoint or args.resume) if (args.checkpoint or args.resume) else None
        if args.evaluate_only and checkpoint_path is None:
            checkpoint_path = output_dir / "best.pt"
        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            if checkpoint.get("architecture") != CF_ARCHITECTURE:
                raise ValueError("Checkpoint architecture does not match the counterfactual VA trainer")
            if checkpoint["adapter_settings"] != adapter.settings:
                raise ValueError("Checkpoint adapter settings do not match the current config")
            old_config = checkpoint["config"]
            for section, keys in {
                "model": ["musicgen", "t5"],
                "cf_training": ["lambda_cf", "cf_margin", "cf_min_delta", "cf_mode", "cf_loss_type"],
            }.items():
                if any(old_config[section][key] != config[section][key] for key in keys):
                    raise ValueError(f"Checkpoint and current {section} configuration differ")
            adapter.load_state_dict(checkpoint["adapter"])
            if not args.evaluate_only:
                optimizer.load_state_dict(checkpoint["optimizer"])
                scaler.load_state_dict(checkpoint["scaler"])
                start_epoch = checkpoint["next_epoch"]
                global_step = checkpoint["global_step"]
                best = checkpoint["best_val_loss"]
                bad_epochs = checkpoint.get("bad_epochs", 0)
                history = checkpoint["history"]
                if checkpoint["world_size"] != world:
                    raise ValueError("Resume with the original GPU count for consistent sampling/accumulation")
                state = checkpoint["rng_states"][rank]
                import random
                random.setstate(state["python"])
                torch.set_rng_state(state["torch"])
                if device.type == "cuda" and state["cuda"] is not None:
                    torch.cuda.set_rng_state(state["cuda"], device)
                log(f"resumed {checkpoint_path}, next_epoch={start_epoch + 1}, optimizer_step={global_step}")

        def make_eval_loader(name):
            selected = select_rows(rows, splits, name)
            local = selected[rank::world]
            loader = DataLoader(local, batch_size=settings["batch_size"], shuffle=False,
                                collate_fn=collate_rows, num_workers=settings["num_workers"])
            return loader, selected

        log(
            f"model_dim={model.lm.dim} T5_dim={model.lm.condition_provider.conditioners['description'].dim} "
            f"trainable_adapter={sum(p.numel() for p in adapter.parameters()):,} "
            f"world_size={world} dtype={dtype} objective={CF_ADAPTER_OBJECTIVE} "
            f"lambda_cf={settings['lambda_cf']} margin={settings['cf_margin']} "
            f"min_delta={settings['cf_min_delta']} mode={settings['cf_mode']}"
        )

        if args.evaluate_only:
            loader, selected = make_eval_loader(args.split)
            report = evaluate_counterfactual(
                model, adapter, loader, cache, device, dtype, config, all_rows=selected,
            )
            if rank == 0:
                path = output_dir / f"evaluation_{args.split}.json"
                path.write_text(
                    json.dumps(
                        {"split": args.split, "songs": len(selected),
                         "checkpoint": str(checkpoint_path), "metrics": report},
                        indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )
                log(json.dumps(report))
            return

        train_rows = select_rows(rows, splits, "train")
        sampler = DistributedSampler(train_rows, num_replicas=world, rank=rank,
                                     shuffle=True, seed=config["seed"], drop_last=False)
        train_loader = DataLoader(train_rows, batch_size=settings["batch_size"], sampler=sampler,
                                  collate_fn=collate_rows, num_workers=settings["num_workers"])
        val_loader, _ = make_eval_loader("val")
        trainable = (
            DistributedDataParallel(adapter, device_ids=[local_rank], broadcast_buffers=False)
            if world > 1 else adapter
        )
        if rank == 0:
            (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            if settings.get("tensorboard", True):
                try:
                    from torch.utils.tensorboard import SummaryWriter
                    writer = SummaryWriter(str(output_dir / "tensorboard"))
                except ImportError:
                    log("TensorBoard is unavailable; train.log and history.json remain enabled")

        if start_epoch >= settings["epochs"]:
            log("No remaining epochs; --epochs is the total target, not additional epochs")

        patience = settings.get("early_stopping_patience", 0)
        min_delta = float(settings.get("early_stopping_min_delta", 0.0))

        for epoch in range(start_epoch, settings["epochs"]):
            sampler.set_epoch(epoch)
            trainable.train()
            totals = empty_cf_sums()
            optimizer.zero_grad(set_to_none=True)
            partial_epoch = False
            accumulation = settings["gradient_accumulation"]
            cf_gen = torch.Generator(device=device)
            cf_gen.manual_seed(config["seed"] + 100003 * (epoch + 1) + rank)

            for i, batch_rows in enumerate(train_loader):
                batch = prepare_batch(batch_rows, cache, device, dtype)
                group_start = (i // accumulation) * accumulation
                divisor = min(accumulation, len(train_loader) - group_start)
                should_step = (i + 1) % accumulation == 0 or i + 1 == len(train_loader)
                sync_context = trainable.no_sync() if world > 1 and not should_step else contextlib.nullcontext()
                with sync_context:
                    with autocast_context(device, dtype):
                        values = student_counterfactual_losses(
                            model, trainable, batch, settings, generator=cf_gen,
                        )
                    if not bool(torch.isfinite(values["loss"])):
                        raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, batch {i + 1}")
                    scaler.scale(values["loss"] / divisor).backward()
                accumulate_cf(totals, values)
                if should_step:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), settings["max_grad_norm"])
                    if not bool(torch.isfinite(grad_norm)) and not scaler.is_enabled():
                        raise RuntimeError("Non-finite adapter gradients")
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled() and scaler.get_scale() < previous_scale:
                        log(f"Skipped an FP16 optimizer update after overflow at epoch={epoch + 1}")
                        continue
                    global_step += 1
                    if rank == 0 and (global_step == 1 or global_step % settings["log_every"] == 0):
                        log(
                            f"epoch={epoch + 1} step={global_step} ce={float(values['ce'].detach()):.6f} "
                            f"neg_ce={float(values['neg_ce'].detach()):.6f} "
                            f"cf_loss={float(values['cf_loss'].detach()):.6f} "
                            f"gap={float(values['gap'].detach()):.6f} "
                            f"loss={float(values['loss'].detach()):.6f} "
                            f"grad_norm={float(grad_norm):.5f}"
                        )
                    if writer:
                        for key in ("ce", "neg_ce", "cf_loss", "gap", "loss"):
                            writer.add_scalar("train/" + key, float(values[key].detach()), global_step)
                        writer.add_scalar("train/grad_norm", float(grad_norm), global_step)
                    if args.max_steps and global_step >= args.max_steps:
                        partial_epoch = i + 1 != len(train_loader)
                        break

            train_metrics = reduce_cf_metrics(totals, device)
            val_metrics = evaluate_counterfactual(
                model, adapter, val_loader, cache, device, dtype, config,
                max_batches=args.max_val_batches,
            )["student"]
            best, bad_epochs, improved = update_early_stopping(
                best, bad_epochs, val_metrics["loss"], min_delta=min_delta,
            )
            record = {
                "epoch": epoch + 1, "epoch_complete": not partial_epoch,
                "global_step": global_step, "train": train_metrics, "val": val_metrics,
                "bad_epochs": bad_epochs,
            }
            history.append(record)
            import random
            rng = {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            rng_states = [None] * world
            if world > 1:
                dist.all_gather_object(rng_states, rng)
            else:
                rng_states[0] = rng
            if rank == 0:
                payload = {
                    "architecture": CF_ARCHITECTURE,
                    "objective": CF_ADAPTER_OBJECTIVE,
                    "adapter": adapter.state_dict(),
                    "adapter_settings": adapter.settings,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "next_epoch": epoch if partial_epoch else epoch + 1,
                    "global_step": global_step,
                    "best_val_loss": best,
                    "bad_epochs": bad_epochs,
                    "history": history,
                    "config": config,
                    "splits": splits,
                    "world_size": world,
                    "rng_states": rng_states,
                }
                atomic_torch_save(payload, output_dir / "latest.pt")
                if improved:
                    atomic_torch_save(payload, output_dir / "best.pt")
                (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
                log(
                    f"epoch={epoch + 1} val_ce={val_metrics['ce']:.6f} "
                    f"val_gap_v={val_metrics['valence_gap']:.6f} "
                    f"val_gap_a={val_metrics['arousal_gap']:.6f} "
                    f"val_cf_loss={val_metrics['cf_loss']:.6f} "
                    f"val_loss={val_metrics['loss']:.6f} saved_best={improved}"
                )
                if writer:
                    for key in ("ce", "cf_valence_ce", "cf_arousal_ce", "valence_gap", "arousal_gap", "cf_loss", "loss"):
                        writer.add_scalar("val/" + key, val_metrics[key], global_step)
                    writer.flush()
            if world > 1:
                dist.barrier()
            if args.max_steps and global_step >= args.max_steps:
                if partial_epoch:
                    log("Step cap reached mid-epoch; resume replays this epoch rather than skipping its remaining songs")
                break
            if should_early_stop(bad_epochs, patience):
                log(f"Early stopping after {bad_epochs} validation epochs without improvement")
                break
    finally:
        if writer:
            writer.close()
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
