#!/usr/bin/env python3
"""Generate fixed-seed VA sweeps or held-out caption/VA comparisons."""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/va_kd.json")
    parser.add_argument("--checkpoint", default="checkpoints/va_kd/best.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=["student", "neutral", "teacher", "shuffled"], default="student")
    parser.add_argument("--prompt", default="A piano instrumental with acoustic accompaniment.")
    parser.add_argument("--valence", type=float, default=0.0)
    parser.add_argument("--arousal", type=float, default=0.0)
    parser.add_argument("--valence-scale", type=float, default=1.0)
    parser.add_argument("--arousal-scale", type=float, default=1.0)
    parser.add_argument("--melody-wav", default="", help="Condition/rhythm melody wav for musicgen-melody")
    parser.add_argument("--melody-dir", default="", help="Optional directory of paired condition wavs for --split")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--axis", choices=["valence", "arousal"])
    parser.add_argument("--split", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=4, help="Held-out songs to generate; 0 selects the whole split")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--cfg-coef", type=float)
    parser.add_argument("--output-dir", default="outputs/va_kd")
    args = parser.parse_args()
    if args.grid and args.axis:
        parser.error("Use either --grid or --axis")
    if args.mode != "student" and (args.grid or args.axis):
        parser.error("VA sweeps require --mode student")
    if args.mode == "shuffled" and not args.split:
        parser.error("Shuffled-VA comparisons require --split")
    if args.limit < 0:
        parser.error("--limit must be non-negative")

    import torch
    import torchaudio
    from emusic import ARCHITECTURE, CF_ARCHITECTURE, MERT_ARCHITECTURE
    from emusic.adapter import VATextAdapter, VAConditioningProvider
    from emusic.config import load_config, project_path
    from emusic.data import condition_audio_index, load_splits, read_annotations, select_rows
    from emusic.runtime import load_musicgen, seed_everything

    config = load_config(args.config)
    settings = config["generation"]
    device = torch.device(args.device)
    model, _ = load_musicgen(config, device)
    if args.mode in {"student", "shuffled"}:
        checkpoint = torch.load(project_path(args.checkpoint), map_location="cpu")
        supported_architectures = {ARCHITECTURE, MERT_ARCHITECTURE, CF_ARCHITECTURE}
        if checkpoint.get("architecture") not in supported_architectures:
            raise ValueError("Unsupported adapter checkpoint")
        if checkpoint.get("architecture") == MERT_ARCHITECTURE and checkpoint.get("stage") != "adapter":
            raise ValueError("MERT checkpoint must contain a trained adapter")
        if checkpoint["adapter_settings"]["text_dim"] != model.lm.dim:
            raise ValueError("Adapter and MusicGen condition dimensions differ")
        for key in ("musicgen", "t5"):
            if checkpoint["config"]["model"][key] != config["model"][key]:
                raise ValueError(f"Checkpoint was trained with a different {key} model")
        adapter = VATextAdapter(**checkpoint["adapter_settings"]).to(device)
        adapter.load_state_dict(checkpoint["adapter"])
        model.lm.condition_provider = VAConditioningProvider(
            model.lm.condition_provider, adapter,
            valence_scale=args.valence_scale, arousal_scale=args.arousal_scale,
        )
        model.lm.eval()
    duration = settings["duration"] if args.duration is None else args.duration
    if not 0 < duration <= model.max_duration:
        raise ValueError(f"Use a generation duration in (0, {model.max_duration}]")
    model.set_generation_params(duration=duration,
                                cfg_coef=settings["cfg_coef"] if args.cfg_coef is None else args.cfg_coef,
                                temperature=settings["temperature"], top_k=settings["top_k"])
    has_melody = "self_wav" in model.lm.condition_provider.conditioners
    condition_files = {}
    if args.split:
        rows = read_annotations(project_path(config["data"]["csv"]), require_emotional=args.mode == "teacher")
        if has_melody:
            cond_dir = args.melody_dir or config["data"].get("condition_audio_dir")
            condition_files = condition_audio_index(
                project_path(config["data"]["audio_dir"]),
                condition_dir=project_path(cond_dir) if cond_dir else None,
                condition_suffix=config["data"].get("condition_suffix", "_condition"),
            )
        splits = load_splits(project_path(config["data"]["splits"]), rows)
        rows = select_rows(rows, splits, args.split)
        if args.mode == "shuffled":
            values = [(row["valence_norm"], row["arousal_norm"]) for row in rows]
            offset = random.Random(config["seed"]).randrange(1, len(values)) if len(values) > 1 else 0
            values = values[offset:] + values[:offset]
            rows = [dict(row, valence_norm=v, arousal_norm=a) for row, (v, a) in zip(rows, values)]
        if args.limit:
            rows = rows[:args.limit]
    else:
        rows = [{"song_id": "custom", "neutral_caption": args.prompt, "emotional_caption": args.prompt,
                 "valence_norm": args.valence, "arousal_norm": args.arousal}]
    seeds = args.seeds or [settings["seed"]]
    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in rows:
        va_pairs = [(row["valence_norm"], row["arousal_norm"])]
        if args.grid:
            va_pairs = list(itertools.product(settings["grid_values"], repeat=2))
        elif args.axis:
            va_pairs = [(value, row["arousal_norm"]) if args.axis == "valence"
                        else (row["valence_norm"], value) for value in settings["grid_values"]]
        for seed, (valence, arousal) in itertools.product(seeds, va_pairs):
            if not -1 <= valence <= 1 or not -1 <= arousal <= 1:
                raise ValueError("VA inputs must be normalized to [-1, 1]")
            prompt = row["emotional_caption"] if args.mode == "teacher" else row["neutral_caption"]
            # Restart the RNG for EVERY VA setting; control comparisons share a seed.
            seed_everything(seed)
            melody_path = None
            melody_wavs = None
            if has_melody:
                if args.melody_wav:
                    melody_path = project_path(args.melody_wav)
                elif row["song_id"] in condition_files:
                    melody_path = condition_files[row["song_id"]]
                if melody_path is not None:
                    from audiocraft.data.audio_utils import convert_audio

                    m_wav, m_sr = torchaudio.load(str(melody_path))
                    m_wav = convert_audio(m_wav, m_sr, model.sample_rate, model.audio_channels)
                    melody_wavs = [m_wav]
            with torch.no_grad():
                attributes, _ = model._prepare_tokens_and_attributes([prompt], None, melody_wavs=melody_wavs)
                if args.mode in {"student", "shuffled"}:
                    attributes[0].text["va"] = f"{valence},{arousal}"
                tokens = model._generate_tokens(attributes, None)
                wav = model.generate_audio(tokens)[0].float().cpu()
            if not bool(torch.isfinite(wav).all()):
                raise RuntimeError(f"Non-finite generated waveform for song {row['song_id']}")
            filename = f"{row['song_id']}_{args.mode}_seed{seed}_v{valence:+.3f}_a{arousal:+.3f}.wav"
            path = output / filename
            # Float WAV preserves actual decoder amplitudes instead of clipping PCM16.
            torchaudio.save(str(path), wav, model.sample_rate, encoding="PCM_F", bits_per_sample=32)
            mono = wav.mean(0)
            item = {
                "file": filename, "song_id": row["song_id"], "mode": args.mode,
                "prompt": prompt, "melody_wav": str(melody_path) if melody_path else None, "valence": valence, "arousal": arousal, "seed": seed,
                "sample_rate": model.sample_rate, "duration": wav.shape[-1] / model.sample_rate,
                "rms": float(mono.square().mean().sqrt()), "peak": float(mono.abs().max()),
                "silence_ratio": float((mono.abs() < 1e-4).float().mean()),
                "tokens_shape": list(tokens.shape),
            }
            manifest.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
