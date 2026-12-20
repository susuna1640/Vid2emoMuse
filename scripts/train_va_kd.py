#!/usr/bin/env python3
"""Train or evaluate a frozen-MusicGen VA text adapter using real-audio CE + KL."""

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/va_kd.json")
    parser.add_argument("--resume", help="Resume adapter/optimizer at the next saved epoch")
    parser.add_argument("--epochs", type=int, help="Total target epochs, including resumed epochs")
    parser.add_argument("--output-dir")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional optimizer-step cap for an execution check")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--checkpoint", help="Adapter checkpoint for held-out evaluation")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from emusic import ARCHITECTURE
    from emusic.adapter import VATextAdapter
    from emusic.config import load_config, project_path
    from emusic.data import (audio_index, check_audio, load_splits, read_annotations,
                             select_rows)
    from emusic.engine import (accumulate, collate_rows, empty_sums, evaluate,
                               predictions, reduce_metrics, student_ce_losses, student_losses)
    from emusic.features import FeatureCache, prepare_batch
    from emusic.runtime import (atomic_torch_save, autocast_context, load_musicgen,
                                seed_everything)

    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.output_dir:
        config["training"]["output_dir"] = args.output_dir
    if config["training"]["epochs"] < 1 or args.max_steps < 0:
        raise ValueError("epochs must be positive and max-steps must be non-negative")
    settings = config["training"]
    ce_only = settings["lambda_kd"] == 0
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Train on the prepared CUDA/genmusic server; local metadata checks do not need CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    seed_everything(config["seed"] + rank)
    output_dir = project_path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = None

    def log(message):
        if rank == 0:
            line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
            print(line, flush=True)
            with (output_dir / "train.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    try:
        rows = read_annotations(project_path(config["data"]["csv"]))
        splits_path = project_path(config["data"]["splits"])
        if not splits_path.is_file():
            raise FileNotFoundError("Prepare splits first: python scripts/prepare_va_data.py --config " + args.config)
        splits = load_splits(splits_path, rows)
        files = audio_index(project_path(config["data"]["audio_dir"]))
        check_audio(rows, files)
        model, dtype = load_musicgen(config, device, training=not args.evaluate_only)
        adapter = VATextAdapter(text_dim=model.lm.dim, **config["adapter"]).to(device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=settings["lr"],
                                      weight_decay=settings["weight_decay"])
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
        cache = FeatureCache(config, model, files, device)
        start_epoch, global_step, best, history = 0, 0, math.inf, []
        checkpoint_path = args.checkpoint if args.evaluate_only else args.resume
        if args.evaluate_only and not checkpoint_path:
            raise ValueError("--evaluate-only requires --checkpoint")
        if checkpoint_path:
            checkpoint = torch.load(project_path(checkpoint_path), map_location="cpu")
            if checkpoint.get("architecture") != ARCHITECTURE:
                raise ValueError(f"This is not a {ARCHITECTURE} checkpoint")
            if checkpoint["adapter_settings"] != adapter.settings:
                raise ValueError("Checkpoint adapter dimensions/scale differ from this configuration")
            if checkpoint["splits"] != splits:
                raise ValueError("Checkpoint and current dataset splits differ")
            old_config = checkpoint["config"]
            for section, keys in {"model": ["musicgen", "t5", "precision"],
                                  "data": ["duration"],
                                  "training": ["lambda_kd", "temperature"]}.items():
                if any(old_config[section][key] != config[section][key] for key in keys):
                    raise ValueError(f"Checkpoint and current {section} configuration differ")
            adapter.load_state_dict(checkpoint["adapter"])
            if not args.evaluate_only:
                optimizer.load_state_dict(checkpoint["optimizer"])
                scaler.load_state_dict(checkpoint["scaler"])
                start_epoch = checkpoint["next_epoch"]
                global_step = checkpoint["global_step"]
                best = checkpoint["best_val_loss"]
                history = checkpoint["history"]
                if checkpoint["world_size"] != world:
                    raise ValueError("Resume with the original GPU count for consistent sampling/accumulation")
                state = checkpoint["rng_states"][rank]
                import random
                random.setstate(state["python"])
                torch.set_rng_state(state["torch"])
                torch.cuda.set_rng_state(state["cuda"], device)
                log(f"resumed {checkpoint_path}, next_epoch={start_epoch + 1}, optimizer_step={global_step}")

        def make_eval_loader(name):
            selected = select_rows(rows, splits, name)
            local = selected[rank::world]  # no DistributedSampler padding/duplicated validation songs
            loader = DataLoader(local, batch_size=settings["batch_size"], shuffle=False,
                                collate_fn=collate_rows, num_workers=settings["num_workers"])
            return loader, selected

        log(f"model_dim={model.lm.dim} T5_dim={model.lm.condition_provider.conditioners['description'].dim} "
            f"trainable_adapter={sum(p.numel() for p in adapter.parameters()):,} "
            f"world_size={world} dtype={dtype} objective={'ce_only' if ce_only else 'ce_plus_kd'} "
            f"lambda_kd={settings['lambda_kd']}")
        if args.evaluate_only:
            loader, selected = make_eval_loader(args.split)
            report = evaluate(model, adapter, loader, cache, device, dtype, config, all_rows=selected)
            if rank == 0:
                path = output_dir / f"evaluation_{args.split}.json"
                path.write_text(json.dumps({"split": args.split, "songs": len(selected),
                                             "checkpoint": str(checkpoint_path), "metrics": report}, indent=2) + "\n",
                                encoding="utf-8")
                log(json.dumps(report))
            return

        train_rows = select_rows(rows, splits, "train")
        sampler = DistributedSampler(train_rows, num_replicas=world, rank=rank,
                                     shuffle=True, seed=config["seed"], drop_last=False)
        train_loader = DataLoader(train_rows, batch_size=settings["batch_size"], sampler=sampler,
                                  collate_fn=collate_rows, num_workers=settings["num_workers"])
        val_loader, _ = make_eval_loader("val")
        trainable = DistributedDataParallel(adapter, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else adapter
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

        for epoch in range(start_epoch, settings["epochs"]):
            sampler.set_epoch(epoch)
            trainable.train()
            totals = empty_sums()
            optimizer.zero_grad(set_to_none=True)
            partial_epoch = False
            accumulation = settings["gradient_accumulation"]
            for i, batch_rows in enumerate(train_loader):
                batch = prepare_batch(batch_rows, cache, device, dtype)
                teacher = None
                if not ce_only:
                    with torch.no_grad(), autocast_context(device, dtype):
                        teacher = predictions(model, batch["tokens"], batch["emotional"])
                group_start = (i // accumulation) * accumulation
                divisor = min(accumulation, len(train_loader) - group_start)
                should_step = (i + 1) % accumulation == 0 or i + 1 == len(train_loader)
                sync_context = trainable.no_sync() if world > 1 and not should_step else contextlib.nullcontext()
                with sync_context:
                    with autocast_context(device, dtype):
                        if ce_only:
                            values = student_ce_losses(model, trainable, batch, settings)
                        else:
                            values = student_losses(model, trainable, batch, teacher, settings)
                    if not bool(torch.isfinite(values["loss"])):
                        raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, batch {i + 1}")
                    scaler.scale(values["loss"] / divisor).backward()
                accumulate(totals, values)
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
                        log(f"epoch={epoch + 1} step={global_step} ce={float(values['ce'].detach()):.6f} "
                            f"kl={float(values['kl'].detach()):.6f} loss={float(values['loss'].detach()):.6f} "
                            f"grad_norm={float(grad_norm):.5f}")
                    if writer:
                        for key in ("ce", "kl", "loss"):
                            writer.add_scalar("train/" + key, float(values[key].detach()), global_step)
                        writer.add_scalar("train/grad_norm", float(grad_norm), global_step)
                    if args.max_steps and global_step >= args.max_steps:
                        partial_epoch = i + 1 != len(train_loader)
                        break
            train_metrics = reduce_metrics(totals, device)
            val_metrics = evaluate(model, adapter, val_loader, cache, device, dtype, config)["student"]
            improved = val_metrics["loss"] < best
            best = min(best, val_metrics["loss"])
            record = {"epoch": epoch + 1, "epoch_complete": not partial_epoch,
                      "global_step": global_step, "train": train_metrics, "val": val_metrics}
            history.append(record)
            import random
            rng = {"python": random.getstate(), "torch": torch.get_rng_state(),
                   "cuda": torch.cuda.get_rng_state(device)}
            rng_states = [None] * world
            if world > 1:
                dist.all_gather_object(rng_states, rng)
            else:
                rng_states[0] = rng
            if rank == 0:
                payload = {
                    "architecture": ARCHITECTURE, "adapter": adapter.state_dict(),
                    "adapter_settings": adapter.settings, "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "next_epoch": epoch if partial_epoch else epoch + 1,
                    "global_step": global_step, "best_val_loss": best, "history": history,
                    "config": config, "splits": splits, "world_size": world, "rng_states": rng_states,
                }
                atomic_torch_save(payload, output_dir / "latest.pt")
                if improved:
                    atomic_torch_save(payload, output_dir / "best.pt")
                (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
                log(f"epoch={epoch + 1} val_ce={val_metrics['ce']:.6f} val_kl={val_metrics['kl']:.6f} "
                    f"val_loss={val_metrics['loss']:.6f} saved_best={improved}")
                if writer:
                    for key in ("ce", "kl", "loss"):
                        writer.add_scalar("val/" + key, val_metrics[key], global_step)
                    writer.flush()
            if world > 1:
                dist.barrier()
            if args.max_steps and global_step >= args.max_steps:
                if partial_epoch:
                    log("Step cap reached mid-epoch; resume replays this epoch rather than skipping its remaining songs")
                break
    finally:
        if writer:
            writer.close()
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
