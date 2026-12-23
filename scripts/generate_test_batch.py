#!/usr/bin/env python3
"""Batched, resumable test-set generation for MusicGen-Melody + VA Adapter."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audiocraft"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/va_cf.json")
    parser.add_argument("--checkpoint", default="checkpoints/va_cf/best.pt")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--modes", nargs="+", choices=["student", "neutral"], default=["student", "neutral"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--cfg-coef", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=250)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=int, default=0, help="0 means all songs in split")
    parser.add_argument("--output-dir", default="outputs/va_cf_test_eval")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def load_fixed_melody(path, target_sr, target_channels, duration):
    import torch.nn.functional as F
    import torchaudio
    from audiocraft.data.audio_utils import convert_audio

    wav, sr = torchaudio.load(str(path))
    wav = convert_audio(wav, sr, target_sr, target_channels)
    target_frames = round(duration * target_sr)
    if wav.shape[-1] >= target_frames:
        wav = wav[:, :target_frames]
    else:
        wav = F.pad(wav, (0, target_frames - wav.shape[-1]))
    return wav


def main():
    args = parse_args()
    import torch
    import torchaudio

    from emusic import ARCHITECTURE, CF_ARCHITECTURE, MERT_ARCHITECTURE
    from emusic.adapter import VATextAdapter, VAConditioningProvider
    from emusic.config import load_config, project_path
    from emusic.data import check_audio, condition_audio_index, load_splits, read_annotations, select_rows
    from emusic.runtime import load_musicgen, seed_everything

    config = load_config(args.config)
    rows = read_annotations(project_path(config["data"]["csv"]), require_emotional=False)
    splits = load_splits(project_path(config["data"]["splits"]), rows)
    rows = select_rows(rows, splits, args.split)
    if args.limit > 0:
        rows = rows[:args.limit]

    device = torch.device(args.device)
    model, _ = load_musicgen(config, device, training=False)
    has_melody = "self_wav" in model.lm.condition_provider.conditioners
    cond_files = {}
    if has_melody:
        cond_dir = config["data"].get("condition_audio_dir")
        cond_files = condition_audio_index(
            project_path(config["data"]["audio_dir"]),
            condition_dir=project_path(cond_dir) if cond_dir else None,
            condition_suffix=config["data"].get("condition_suffix", "_condition"),
        )
        check_audio(rows, cond_files, label="condition audio")

    base_provider = model.lm.condition_provider
    va_provider = None
    if "student" in args.modes:
        ckpt = torch.load(project_path(args.checkpoint), map_location="cpu")
        if ckpt.get("architecture") not in {ARCHITECTURE, MERT_ARCHITECTURE, CF_ARCHITECTURE}:
            raise ValueError(f"Unsupported checkpoint architecture: {ckpt.get('architecture')}")
        adapter = VATextAdapter(**ckpt["adapter_settings"]).to(device).eval()
        adapter.load_state_dict(ckpt["adapter"])
        va_provider = VAConditioningProvider(base_provider, adapter)

    model.set_generation_params(
        duration=args.duration,
        cfg_coef=args.cfg_coef,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    out_root = project_path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    bs = max(1, args.batch_size)

    for mode in args.modes:
        mode_dir = out_root / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        model.lm.condition_provider = va_provider if mode == "student" else base_provider
        model.lm.eval()
        t0 = time.time()
        generated_now = 0
        manifest = []

        ordered_rows = sorted(rows, key=lambda r: (len(r["neutral_caption"]), r["song_id"]))
        for b_idx, start in enumerate(range(0, len(ordered_rows), bs)):
            batch_rows = ordered_rows[start:start + bs]
            pending = [r for r in batch_rows if not (mode_dir / f"{r['song_id']}.wav").is_file()]
            if pending:
                prompts = [r["neutral_caption"] for r in pending]
                melody_wavs = None
                if has_melody:
                    melody_wavs = [
                        load_fixed_melody(cond_files[r["song_id"]], model.sample_rate, model.audio_channels, args.duration)
                        for r in pending
                    ]
                seed_everything(args.seed + b_idx)
                with torch.no_grad():
                    attrs, _ = model._prepare_tokens_and_attributes(prompts, None, melody_wavs=melody_wavs)
                    if mode == "student":
                        for attr, r in zip(attrs, pending):
                            attr.text["va"] = f"{r['valence_norm']},{r['arousal_norm']}"
                    tokens = model._generate_tokens(attrs, None)
                    wavs = model.generate_audio(tokens).float().cpu()
                for r, wav in zip(pending, wavs):
                    if not bool(torch.isfinite(wav).all()):
                        raise RuntimeError(f"Non-finite waveform for {r['song_id']} ({mode})")
                    save_path = mode_dir / f"{r['song_id']}.wav"
                    tmp_path = mode_dir / f".tmp_{r['song_id']}.wav"
                    torchaudio.save(str(tmp_path), wav, model.sample_rate, encoding="PCM_F", bits_per_sample=32)
                    tmp_path.replace(save_path)
                    generated_now += 1
                elapsed = time.time() - t0
                done = min(start + len(batch_rows), len(rows))
                rate = generated_now / max(elapsed, 1e-3)
                print(f"[{mode}] {done}/{len(rows)} songs done ({generated_now} newly generated, {rate:.2f} songs/s)", flush=True)

            for r in batch_rows:
                sid = r["song_id"]
                manifest.append({
                    "file": f"{sid}.wav",
                    "song_id": sid,
                    "mode": mode,
                    "prompt": r["neutral_caption"],
                    "melody_wav": str(cond_files[sid]) if has_melody else None,
                    "valence": r["valence_norm"],
                    "arousal": r["arousal_norm"],
                    "seed": args.seed + b_idx,
                    "duration": args.duration,
                    "sample_rate": model.sample_rate,
                })

        (mode_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[{mode}] COMPLETE: {len(manifest)} songs in {mode_dir} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
