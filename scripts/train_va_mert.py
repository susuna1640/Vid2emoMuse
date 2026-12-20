#!/usr/bin/env python3
"""Stage 2: distill an emotional-text teacher into the VA adapter in MERT space."""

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
    parser.add_argument("--config", default="configs/va_mert.json")
    parser.add_argument("--bridge-checkpoint", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler

    from emusic import MERT_ADAPTER_OBJECTIVE, MERT_ARCHITECTURE
    from emusic.adapter import VATextAdapter
    from emusic.bridge import BRIDGE_TYPE, MERTBridge
    from emusic.config import load_config, project_path
    from emusic.data import audio_index, check_audio, load_splits, read_annotations, select_rows
    from emusic.engine import (accumulate_mert, collate_rows, empty_mert_sums, reduce_mert_metrics,
                               student_mert_losses)
    from emusic.features import FeatureCache, prepare_batch
    from emusic.monitoring import should_early_stop, update_early_stopping
    from emusic.runtime import atomic_torch_save, autocast_context, load_musicgen, seed_everything

    config = load_config(args.config)
    settings = config["mert_training"]
    if args.output_dir:
        settings = dict(settings, output_dir=args.output_dir)
    if args.epochs is not None:
        settings = dict(settings, epochs=args.epochs)
    if settings["epochs"] < 1 or args.max_steps < 0:
        raise ValueError("epochs must be positive and max-steps must be non-negative")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("MERT adapter training requires the prepared CUDA/genmusic server")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    seed_everything(config["seed"] + rank)
    output_dir = project_path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    if rank == 0 and settings.get("tensorboard", False):
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    def log(message):
        if rank == 0:
            line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
            print(line, flush=True)
            with (output_dir / "train.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    try:
        rows = read_annotations(project_path(config["data"]["csv"]))
        splits = load_splits(project_path(config["data"]["splits"]), rows)
        files = audio_index(project_path(config["data"]["audio_dir"]))
        check_audio(rows, files)
        model, dtype = load_musicgen(config, device, training=True)
        token_cache = FeatureCache(config, model, files, device)
        bridge_checkpoint = torch.load(project_path(args.bridge_checkpoint), map_location="cpu")
        expected_time_alignment = {
            "method": "physical_window_fraction_v1",
            "duration": config["data"]["duration"],
            "window_seconds": config["mert"]["window_seconds"],
            "musicgen_frame_rate": model.frame_rate,
            "feature_cache_schema": 2,
        }
        if bridge_checkpoint.get("bridge_type") != BRIDGE_TYPE:
            raise ValueError("--bridge-checkpoint uses the old Bridge architecture; train a temporal Bridge first")
        if bridge_checkpoint.get("architecture") != MERT_ARCHITECTURE or bridge_checkpoint.get("stage") != "bridge":
            raise ValueError("--bridge-checkpoint is not a compatible MERT bridge checkpoint")
        if bridge_checkpoint["splits"] != splits:
            raise ValueError("Bridge checkpoint and current dataset splits differ")
        if bridge_checkpoint["model"] != config["model"] or bridge_checkpoint["mert"] != config["mert"]:
            raise ValueError("Bridge checkpoint uses different MusicGen/T5/MERT settings")
        bridge_time_alignment = bridge_checkpoint.get("bridge_time_alignment")
        if not isinstance(bridge_time_alignment, dict) or any(
                bridge_time_alignment.get(key) != value
                for key, value in expected_time_alignment.items()):
            raise ValueError("Bridge checkpoint uses different temporal alignment settings")
        time_alignment = bridge_time_alignment
        bridge = MERTBridge(**bridge_checkpoint["bridge_settings"]).to(device)
        bridge.load_state_dict(bridge_checkpoint["bridge"])
        bridge.eval().requires_grad_(False)
        if bridge.settings["lm_dim"] != model.lm.dim:
            raise ValueError("Bridge and MusicGen condition dimensions differ")
        expected_windows = math.ceil(config["data"]["duration"] / config["mert"]["window_seconds"])
        if bridge.settings["num_windows"] != expected_windows or bridge.settings["window_seconds"] != config["mert"]["window_seconds"]:
            raise ValueError("Bridge window count differs from current MERT configuration")

        adapter = VATextAdapter(text_dim=model.lm.dim, **config["adapter"]).to(device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=settings["lr"],
                                      weight_decay=settings["weight_decay"])
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
        start_epoch, global_step, best, bad_epochs, history = 0, 0, math.inf, 0, []
        if args.resume:
            checkpoint = torch.load(project_path(args.resume), map_location="cpu")
            if checkpoint.get("architecture") != MERT_ARCHITECTURE or checkpoint.get("stage") != "adapter":
                raise ValueError("Resume checkpoint is not a MERT adapter checkpoint")
            if checkpoint.get("objective") != MERT_ADAPTER_OBJECTIVE:
                raise ValueError("Resume checkpoint uses a different MERT adapter objective")
            if checkpoint.get("bridge_type") != BRIDGE_TYPE or checkpoint.get("bridge_settings") != bridge.settings:
                raise ValueError("Resume checkpoint uses a different Bridge architecture or settings")
            if checkpoint.get("bridge_time_alignment") != time_alignment:
                raise ValueError("Resume checkpoint uses different Bridge temporal alignment settings")
            if checkpoint["adapter_settings"] != adapter.settings or checkpoint["splits"] != splits:
                raise ValueError("Adapter checkpoint settings or splits differ from this run")
            if checkpoint["bridge"] != str(project_path(args.bridge_checkpoint)):
                raise ValueError("Resume checkpoint uses a different bridge checkpoint")
            adapter.load_state_dict(checkpoint["adapter"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
            start_epoch = checkpoint["next_epoch"]
            global_step = checkpoint["global_step"]
            best = checkpoint["best_val_loss"]
            bad_epochs = checkpoint.get("bad_epochs", 0)
            history = checkpoint["history"]

        train_rows = select_rows(rows, splits, "train")
        val_rows = select_rows(rows, splits, "val")
        train_sampler = DistributedSampler(train_rows, num_replicas=world, rank=rank,
                                           shuffle=True, seed=config["seed"], drop_last=False)
        train_loader = DataLoader(train_rows, batch_size=settings["batch_size"], sampler=train_sampler,
                                  collate_fn=collate_rows, num_workers=settings["num_workers"])
        val_loader = DataLoader(val_rows[rank::world], batch_size=settings["batch_size"], shuffle=False,
                                collate_fn=collate_rows, num_workers=settings["num_workers"])
        trainable = DistributedDataParallel(adapter, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else adapter

        def make_batch(batch_rows):
            return prepare_batch(batch_rows, token_cache, device, dtype)

        @torch.no_grad()
        def evaluate():
            adapter.eval()
            totals = empty_mert_sums(include_ce=True, mert_key="mert_teacher")
            for batch_rows in val_loader:
                batch = make_batch(batch_rows)
                with autocast_context(device, dtype):
                    values = student_mert_losses(model, adapter, bridge, batch, settings)
                accumulate_mert(totals, values, include_ce=True, mert_key="mert_teacher")
            return reduce_mert_metrics(totals, device, settings["lambda_mert"], include_ce=True,
                                       mert_key="mert_teacher")

        log(f"adapter={sum(p.numel() for p in adapter.parameters()):,} teacher_and_bridge=frozen "
            f"objective={MERT_ADAPTER_OBJECTIVE} lambda_mert={settings['lambda_mert']} world_size={world} "
            f"tensorboard={writer is not None} early_stop_patience="
            f"{settings.get('early_stopping_patience', 0)} min_delta="
            f"{settings.get('early_stopping_min_delta', 0.0)}")
        for epoch in range(start_epoch, settings["epochs"]):
            train_sampler.set_epoch(epoch)
            trainable.train()
            totals = empty_mert_sums(include_ce=True, mert_key="mert_teacher")
            optimizer.zero_grad(set_to_none=True)
            accumulation = settings["gradient_accumulation"]
            partial_epoch = False
            for index, batch_rows in enumerate(train_loader):
                batch = make_batch(batch_rows)
                group_start = (index // accumulation) * accumulation
                divisor = min(accumulation, len(train_loader) - group_start)
                should_step = (index + 1) % accumulation == 0 or index + 1 == len(train_loader)
                sync = trainable.no_sync() if world > 1 and not should_step else contextlib.nullcontext()
                with sync:
                    with autocast_context(device, dtype):
                        values = student_mert_losses(model, trainable, bridge, batch, settings)
                    if not bool(torch.isfinite(values["loss"])):
                        raise RuntimeError(f"Non-finite adapter loss at epoch {epoch + 1}, batch {index + 1}")
                    scaler.scale(values["loss"] / divisor).backward()
                accumulate_mert(totals, values, include_ce=True, mert_key="mert_teacher")
                if should_step:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), settings["max_grad_norm"])
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    should_log = global_step == 1 or global_step % settings["log_every"] == 0
                    if rank == 0 and should_log:
                        log(f"epoch={epoch + 1} step={global_step} ce={float(values['ce']):.6f} "
                            f"mert_teacher={float(values['mert_teacher']):.6f} loss={float(values['loss']):.6f} "
                            f"grad_norm={float(grad_norm):.5f}")
                        if writer is not None:
                            writer.add_scalar("train/ce", float(values["ce"]), global_step)
                            writer.add_scalar("train/mert_teacher", float(values["mert_teacher"]), global_step)
                            writer.add_scalar("train/total_loss", float(values["loss"]), global_step)
                            writer.add_scalar("train/grad_norm", float(grad_norm), global_step)
                    if args.max_steps and global_step >= args.max_steps:
                        partial_epoch = index + 1 != len(train_loader)
                        break
            train_metrics = reduce_mert_metrics(totals, device, settings["lambda_mert"], include_ce=True,
                                                mert_key="mert_teacher")
            val_metrics = evaluate()
            best, bad_epochs, improved = update_early_stopping(
                best, bad_epochs, val_metrics["loss"], settings.get("early_stopping_min_delta", 0.0)
            )
            history.append({"epoch": epoch + 1, "epoch_complete": not partial_epoch,
                            "global_step": global_step, "bad_epochs": bad_epochs,
                            "train": train_metrics, "val": val_metrics})
            if rank == 0:
                payload = {
                    "architecture": MERT_ARCHITECTURE, "stage": "adapter", "objective": MERT_ADAPTER_OBJECTIVE,
                    "adapter": adapter.state_dict(),
                    "adapter_settings": adapter.settings, "bridge": str(project_path(args.bridge_checkpoint)),
                    "bridge_type": BRIDGE_TYPE, "bridge_time_alignment": time_alignment,
                    "bridge_settings": bridge.settings, "mert": dict(config["mert"]), "model": dict(config["model"]),
                    "splits": splits, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "next_epoch": epoch + 1, "global_step": global_step, "best_val_loss": best,
                    "bad_epochs": bad_epochs, "history": history, "config": config,
                }
                atomic_torch_save(payload, output_dir / "latest.pt")
                if improved:
                    atomic_torch_save(payload, output_dir / "best.pt")
                (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
                log(f"epoch={epoch + 1} val_ce={val_metrics['ce']:.6f} "
                    f"val_mert_teacher={val_metrics['mert_teacher']:.6f} val_loss={val_metrics['loss']:.6f} "
                    f"saved_best={improved} bad_epochs={bad_epochs}")
                if writer is not None:
                    for split, metrics in (("train", train_metrics), ("val", val_metrics)):
                        for key in ("ce", "mert_teacher", "smooth_l1", "cosine", "loss"):
                            writer.add_scalar(f"{split}/{key}", metrics[key], epoch + 1)
                    writer.add_scalar("monitoring/bad_epochs", bad_epochs, epoch + 1)
                    writer.flush()
            early_stop = should_early_stop(bad_epochs, settings.get("early_stopping_patience", 0))
            if world > 1:
                dist.barrier()
            if args.max_steps and global_step >= args.max_steps:
                break
            if early_stop:
                log(f"early_stop epoch={epoch + 1} bad_epochs={bad_epochs} "
                    f"patience={settings['early_stopping_patience']}")
                break
    finally:
        if writer is not None:
            writer.close()
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
