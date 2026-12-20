#!/usr/bin/env python3
"""Compute VGGish FAD for a generated manifest against DEAM test audio.

The upstream package reads every directory entry as audio.  This command stages
only WAV symlinks in temporary directories, so ``manifest.json`` can never be
mistaken for an audio input.  Generated and real audio are both decoded,
downmixed and resampled by frechet-audio-distance to the same 16 kHz mono VGGish
input representation.
"""

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emusic.config import load_config, project_path
from emusic.data import audio_index, load_splits, read_annotations, select_rows
from emusic.evaluation import load_generated_manifest, validate_manifest_split


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Generated-audio manifest.json for one evaluated method.")
    parser.add_argument("--config", default="configs/va_mert.json")
    parser.add_argument("--split", choices=("test",), default="test")
    parser.add_argument("--fad-cache-dir", default="models/fad-vggish/vggish",
                        help="Offline torch.hub cache containing the pinned VGGish source and weights.")
    parser.add_argument("--reference-embeddings", type=Path,
                        help="Optional .npy cache for DEAM test-audio embeddings.")
    parser.add_argument("--generated-embeddings", type=Path,
                        help="Optional .npy cache for this method's generated-audio embeddings.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination JSON; refuses to overwrite an existing result.")
    return parser.parse_args()


@contextmanager
def audio_only_directory(paths, prefix):
    """Expose a stable, WAV-only temporary directory to the upstream FAD code."""
    with tempfile.TemporaryDirectory(prefix=prefix) as temporary:
        directory = Path(temporary)
        for index, path in enumerate(paths):
            suffix = path.suffix.lower()
            if suffix != ".wav":
                raise ValueError(f"FAD inputs must be WAV files: {path}")
            (directory / f"{index:06d}{suffix}").symlink_to(path)
        yield directory


def resolve_reference_audio(config, split):
    rows = read_annotations(project_path(config["data"]["csv"]))
    splits = load_splits(project_path(config["data"]["splits"]), rows)
    selected = select_rows(rows, splits, split)
    index = audio_index(project_path(config["data"]["audio_dir"]))
    missing = [row["song_id"] for row in selected if row["song_id"] not in index]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} reference audio files, e.g. {missing[:10]}")
    return selected, [index[row["song_id"]].resolve() for row in selected]


def main():
    args = parse_args()
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing FAD result: {output_path}")
    config = load_config(args.config)
    target_rows, reference_audio = resolve_reference_audio(config, args.split)
    generated = load_generated_manifest(args.manifest)
    manifest_metadata = validate_manifest_split(generated, target_rows, expected_samples_per_song=3)
    generated_audio = [record["audio_path"] for record in generated]
    fad_cache_dir = project_path(args.fad_cache_dir).resolve()
    expected_vggish_source = fad_cache_dir / "harritaylor_torchvggish_main" / "hubconf.py"
    if not expected_vggish_source.is_file():
        raise FileNotFoundError(
            f"Pinned offline VGGish source is missing: {expected_vggish_source}"
        )

    # Import only after all data checks so a bad manifest never initializes a model.
    from frechet_audio_distance import FrechetAudioDistance

    reference_embeddings = (args.reference_embeddings.resolve()
                            if args.reference_embeddings else None)
    generated_embeddings = (args.generated_embeddings.resolve()
                            if args.generated_embeddings else None)
    with audio_only_directory(reference_audio, "fad-reference-") as background_dir, \
            audio_only_directory(generated_audio, "fad-generated-") as generated_dir:
        metric = FrechetAudioDistance(
            ckpt_dir=str(fad_cache_dir), model_name="vggish", sample_rate=16000,
            channels=1, use_pca=False, use_activation=False, verbose=True,
        )
        score = metric.score(
            str(background_dir), str(generated_dir),
            background_embds_path=str(reference_embeddings) if reference_embeddings else None,
            eval_embds_path=str(generated_embeddings) if generated_embeddings else None,
        )
    if score < 0:
        raise RuntimeError("frechet-audio-distance returned a failure score")
    result = {
        "metric": "FAD",
        "extractor": "VGGish",
        "frechet_audio_distance_version": importlib.metadata.version("frechet_audio_distance"),
        "split": args.split,
        "reference_audio": len(reference_audio),
        "generated_manifest": str(args.manifest.resolve()),
        **manifest_metadata,
        "fad": float(score),
        "settings": {
            "sample_rate": 16000,
            "channels": 1,
            "use_pca": False,
            "use_activation": False,
            "fad_cache_dir": str(fad_cache_dir),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
