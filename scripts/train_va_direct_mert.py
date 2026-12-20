#!/usr/bin/env python3
"""Ablation: jointly train an Adapter and a randomly initialized Bridge on GT MERT."""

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
    parser.add_argument("--config", default="configs/va_mert_direct.json")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler

    from emusic import MERT_ARCHITECTURE, MERT_DIRECT_ADAPTER_OBJECTIVE
    from emusic.adapter import VATextAdapter
    from emusic.bridge import BRIDGE_TYPE, MERTBridge
    from emusic.config import load_config, project_path
    from emusic.data import audio_index, check_audio, load_splits, read_annotations, select_rows
    from emusic.engine import (accumulate_mert, collate_rows, empty_mert_sums, reduce_mert_metrics,
                               student_direct_mert_losses)
    from emusic.features import FeatureCache, prepare_batch
    from emusic.mert import (LocalMERT, MERTFeatureCache, MERTNormalizer, fit_mert_normalizer,
                             prepare_mert_batch)
    from emusic.runtime import atomic_torch_save, autocast_context, load_musicgen, seed_everything

    config = load_config(args.config)
    settings = config["direct_mert_training"]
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
        raise RuntimeError("Direct GT-MERT training requires the prepared CUDA/genmusic server")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    seed_everything(config["seed"] + rank)
    output_dir = project_path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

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
        mert = LocalMERT(config["mert"], device)
        token_cache = FeatureCache(config, model, files, device)
        mert_cache = MERTFeatureCache(config, files, mert)
        train_rows = select_rows(rows, splits, "train")
        val_rows = select_rows(rows, splits, "val")

        if rank == 0:
            normalizer = fit_mert_normalizer(train_rows, mert_cache)
        else:
            normalizer = MERTNormalizer(torch.zeros(mert.feature_dim), torch.ones(mert.feature_dim))
        normalizer = normalizer.to(device).eval().requires_grad_(False)
        if world > 1:
            dist.broadcast(normalizer.mean, src=0)
            dist.broadcast(normalizer.std, src=0)

        windows = math.ceil(config["data"]["duration"] / config["mert"]["window_seconds"])
        bridge_settings = config["bridge"]
        if bridge_settings["max_windows"] != windows:
            raise ValueError("bridge.max_windows must match the configured MERT window count")
        time_alignment = {
            "method": "physical_window_fraction_v1",
            "duration": config["data"]["duration"],
            "window_seconds": config["mert"]["window_seconds"],
            "musicgen_frame_rate": model.frame_rate,
            "feature_cache_schema": 2,
            "mert_cache_identity": mert_cache.identity,
        }
        bridge = MERTBridge(
            model.lm.dim, mert.feature_dim, windows, config["mert"]["window_seconds"],
            hidden_dim=bridge_settings["hidden_dim"], num_heads=bridge_settings["num_heads"],
            num_layers=bridge_settings["num_layers"], ffn_multiplier=bridge_settings["ffn_multiplier"],
            dropout=bridge_settings["dropout"],
        ).to(device)
        adapter = VATextAdapter(text_dim=model.lm.dim, **config["adapter"]).to(device)
        trainable_parameters = list(adapter.parameters()) + list(bridge.parameters())
        optimizer = torch.optim.AdamW(trainable_parameters, lr=settings["lr"],
                                      weight_decay=settings["weight_decay"])
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
        start_epoch, global_step, best, history = 0, 0, math.inf, []
        if args.resume:
            checkpoint = torch.load(project_path(args.resume), map_location="cpu")
            if checkpoint.get("architecture") != MERT_ARCHITECTURE or checkpoint.get("stage") != "adapter":
                raise ValueError("Resume checkpoint is not a direct GT-MERT adapter checkpoint")
            if checkpoint.get("objective") != MERT_DIRECT_ADAPTER_OBJECTIVE:
                raise ValueError("Resume checkpoint uses a different adapter objective")
            if checkpoint.get("bridge_type") != BRIDGE_TYPE or checkpoint.get("bridge_settings") != bridge.settings:
                raise ValueError("Resume checkpoint uses a different Bridge architecture or settings")
            if checkpoint.get("bridge_time_alignment") != time_alignment:
                raise ValueError("Resume checkpoint uses different MERT time-alignment settings")
            if checkpoint["adapter_settings"] != adapter.settings or checkpoint["splits"] != splits:
                raise ValueError("Adapter checkpoint settings or splits differ from this run")
            adapter.load_state_dict(checkpoint["adapter"])
            bridge.load_state_dict(checkpoint["bridge"])
            normalizer.load_state_dict(checkpoint["normalizer"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
            start_epoch = checkpoint["next_epoch"]
            global_step = checkpoint["global_step"]
            best = checkpoint["best_val_loss"]
            history = checkpoint["history"]

        train_sampler = DistributedSampler(train_rows, num_replicas=world, rank=rank,
                                           shuffle=True, seed=config["seed"], drop_last=False)
        train_loader = DataLoader(train_rows, batch_size=settings["batch_size"], sampler=train_sampler,
                                  collate_fn=collate_rows, num_workers=settings["num_workers"])
        val_loader = DataLoader(val_rows[rank::world], batch_size=settings["batch_size"], shuffle=False,
                                collate_fn=collate_rows, num_workers=settings["num_workers"])
        adapter_trainable = (DistributedDataParallel(adapter, device_ids=[local_rank], broadcast_buffers=False)
                             if world > 1 else adapter)
        bridge_trainable = (DistributedDataParallel(bridge, device_ids=[local_rank], broadcast_buffers=False)
                            if world > 1 else bridge)

        def make_batch(batch_rows):
            batch = prepare_batch(batch_rows, token_cache, device, dtype)
            batch.update(prepare_mert_batch(batch_rows, mert_cache, device))
            return batch

        @torch.no_grad()
        def evaluate():
            adapter.eval()
            bridge.eval()
            totals = empty_mert_sums(include_ce=True, mert_key="mert_gt")
            for batch_rows in val_loader:
                batch = make_batch(batch_rows)
                with autocast_context(device, dtype):
                    values = student_direct_mert_losses(model, adapter, bridge, normalizer, batch, settings)
                accumulate_mert(totals, values, include_ce=True, mert_key="mert_gt")
            return reduce_mert_metrics(totals, device, settings["lambda_mert"], include_ce=True,
                                       mert_key="mert_gt")

        log(f"adapter={sum(p.numel() for p in adapter.parameters()):,} "
            f"bridge={sum(p.numel() for p in bridge.parameters()):,} jointly_trainable "
            f"objective={MERT_DIRECT_ADAPTER_OBJECTIVE} teacher=unused "
            f"lambda_mert={settings['lambda_mert']} world_size={world}")
        for epoch in range(start_epoch, settings["epochs"]):
            train_sampler.set_epoch(epoch)
            adapter_trainable.train()
            bridge_trainable.train()
            totals = empty_mert_sums(include_ce=True, mert_key="mert_gt")
            optimizer.zero_grad(set_to_none=True)
            accumulation = settings["gradient_accumulation"]
            partial_epoch = False
            for index, batch_rows in enumerate(train_loader):
                batch = make_batch(batch_rows)
                group_start = (index // accumulation) * accumulation
                divisor = min(accumulation, len(train_loader) - group_start)
                should_step = (index + 1) % accumulation == 0 or index + 1 == len(train_loader)
                sync = contextlib.ExitStack()
                if world > 1 and not should_step:
                    sync.enter_context(adapter_trainable.no_sync())
                    sync.enter_context(bridge_trainable.no_sync())
                with sync:
                    with autocast_context(device, dtype):
                        values = student_direct_mert_losses(
                            model, adapter_trainable, bridge_trainable, normalizer, batch, settings,
                        )
                    if not bool(torch.isfinite(values["loss"])):
                        raise RuntimeError(f"Non-finite direct GT-MERT loss at epoch {epoch + 1}, batch {index + 1}")
                    scaler.scale(values["loss"] / divisor).backward()
                accumulate_mert(totals, values, include_ce=True, mert_key="mert_gt")
                if should_step:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, settings["max_grad_norm"])
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if rank == 0 and (global_step == 1 or global_step % settings["log_every"] == 0):
                        log(f"epoch={epoch + 1} step={global_step} ce={float(values['ce']):.6f} "
                            f"mert_gt={float(values['mert_gt']):.6f} loss={float(values['loss']):.6f} "
                            f"grad_norm={float(grad_norm):.5f}")
                    if args.max_steps and global_step >= args.max_steps:
                        partial_epoch = index + 1 != len(train_loader)
                        break
            train_metrics = reduce_mert_metrics(totals, device, settings["lambda_mert"], include_ce=True,
                                                mert_key="mert_gt")
            val_metrics = evaluate()
            improved = val_metrics["loss"] < best
            best = min(best, val_metrics["loss"])
            history.append({"epoch": epoch + 1, "epoch_complete": not partial_epoch,
                            "global_step": global_step, "train": train_metrics, "val": val_metrics})
            if rank == 0:
                payload = {
                    "architecture": MERT_ARCHITECTURE, "stage": "adapter",
                    "objective": MERT_DIRECT_ADAPTER_OBJECTIVE,
                    "adapter": adapter.state_dict(), "adapter_settings": adapter.settings,
                    "bridge": bridge.state_dict(), "bridge_type": BRIDGE_TYPE,
                    "bridge_settings": bridge.settings, "bridge_time_alignment": time_alignment,
                    "normalizer": normalizer.state_dict(), "mert": dict(config["mert"]),
                    "model": dict(config["model"]), "splits": splits,
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "next_epoch": epoch + 1, "global_step": global_step, "best_val_loss": best,
                    "history": history, "config": config,
                }
                atomic_torch_save(payload, output_dir / "latest.pt")
                if improved:
                    atomic_torch_save(payload, output_dir / "best.pt")
                (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
                log(f"epoch={epoch + 1} val_ce={val_metrics['ce']:.6f} "
                    f"val_mert_gt={val_metrics['mert_gt']:.6f} val_loss={val_metrics['loss']:.6f} "
                    f"saved_best={improved}")
            if world > 1:
                dist.barrier()
            if args.max_steps and global_step >= args.max_steps:
                break
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
