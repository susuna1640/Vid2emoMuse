#!/usr/bin/env python3
"""Compute paired CLAP similarity between audio and DEAM neutral captions.

For generated music, pairing is taken solely from a generation ``manifest.json``
and the fixed DEAM split.  ``--gt-reference`` instead scores the original DEAM
test audio against the same neutral captions.  In particular, even the
emotion-text prompting baseline is scored against ``neutral_caption`` so prompt
wording cannot give it an artificial text-side advantage.
"""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emusic.config import load_config, project_path
from emusic.data import (audio_index, check_audio, load_splits, read_annotations,
                         select_rows)
from emusic.evaluation import load_generated_manifest, validate_manifest_split


CHECKPOINT_FILENAMES = {
    "630k-audioset": "630k-audioset-best.pt",
    "630k": "630k-best.pt",
    "music_audioset": "music_audioset_epoch_15_esc_90.14.pt",
    "music_speech": "music_speech_epoch_15_esc_89.25.pt",
    "music_speech_audioset": "music_speech_audioset_epoch_15_esc_89.98.pt",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path,
                        help="Generated-audio manifest.json for one evaluated method.")
    source.add_argument("--gt-reference", action="store_true",
                        help="Score original DEAM audio as the optional GT CLAP reference.")
    parser.add_argument("--config", default="configs/va_mert.json")
    parser.add_argument("--split", choices=("test",), default="test")
    parser.add_argument("--clap-cache-dir", default="models/clap",
                        help="Directory containing the selected offline LAION-CLAP checkpoint.")
    parser.add_argument("--submodel", choices=sorted(CHECKPOINT_FILENAMES),
                        default="music_audioset",
                        help="LAION-CLAP checkpoint family (default: music_audioset).")
    parser.add_argument("--audio-load-workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination JSON; refuses to overwrite an existing result.")
    return parser.parse_args()


def neutral_caption_lookup(config, split):
    rows = read_annotations(project_path(config["data"]["csv"]))
    splits = load_splits(project_path(config["data"]["splits"]), rows)
    selected = select_rows(rows, splits, split)
    return selected, {str(row["song_id"]): row["neutral_caption"] for row in selected}


def gt_reference_records(config, split, selected_rows):
    """Build deterministic real-audio/caption pairs for the optional GT row."""
    files = audio_index(project_path(config["data"]["audio_dir"]))
    check_audio(selected_rows, files)
    return [
        {"song_id": str(row["song_id"]), "audio_path": files[row["song_id"]].resolve()}
        for row in selected_rows
    ]


def main():
    args = parse_args()
    if args.audio_load_workers < 1:
        raise ValueError("--audio-load-workers must be positive")
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing CLAP result: {output_path}")
    config = load_config(args.config)
    target_rows, captions = neutral_caption_lookup(config, args.split)
    if args.manifest:
        records = load_generated_manifest(args.manifest)
        source_metadata = {
            "evaluation_unit": "generated_audio",
            "generated_manifest": str(args.manifest.resolve()),
            **validate_manifest_split(records, target_rows, expected_samples_per_song=3),
        }
    else:
        records = gt_reference_records(config, args.split, target_rows)
        source_metadata = {
            "evaluation_unit": "real_audio",
            "reference_audio": "DEAM original test audio",
            "songs": len(records),
            "samples": len(records),
            "samples_per_song": 1,
        }
    ordered_captions = [captions[record["song_id"]] for record in records]
    if any(not isinstance(caption, str) or not caption.strip() for caption in ordered_captions):
        raise ValueError("Every selected DEAM song must have a non-empty neutral caption")

    cache_dir = project_path(args.clap_cache_dir).resolve()
    checkpoint = cache_dir / CHECKPOINT_FILENAMES[args.submodel]
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Offline CLAP checkpoint is missing: {checkpoint}. "
            "Download this exact checkpoint into --clap-cache-dir before evaluating."
        )

    # The package wrapper exposes ordered text/audio embedding helpers; do not
    # use its directory-level API because it relies on arbitrary os.listdir order.
    from frechet_audio_distance.clap_score import CLAPScore
    from frechet_audio_distance.utils import load_audio_task

    scorer = CLAPScore(
        ckpt_dir=str(cache_dir), submodel_name=args.submodel, verbose=True,
        audio_load_worker=args.audio_load_workers, enable_fusion=False,
    )
    audio_arrays = [
        load_audio_task(str(record["audio_path"]), scorer.sample_rate, 1, dtype="float32")
        for record in records
    ]
    text_embeddings = scorer.get_text_embeddings(ordered_captions)
    audio_embeddings = scorer.get_audio_embeddings(audio_arrays, scorer.sample_rate)
    if len(text_embeddings) != len(records) or len(audio_embeddings) != len(records):
        raise RuntimeError("CLAP returned an unexpected number of embeddings")
    mean, std = scorer.calculate_clap_score(text_embeddings, audio_embeddings,
                                            batch_size=len(records))
    if mean == -1:
        raise RuntimeError("frechet-audio-distance CLAP scoring failed")
    result = {
        "metric": "CLAP",
        "evaluator": "LAION-CLAP",
        "laion_clap_version": importlib.metadata.version("laion_clap"),
        "frechet_audio_distance_version": importlib.metadata.version("frechet_audio_distance"),
        "split": args.split,
        "caption_field": "neutral_caption",
        **source_metadata,
        "clap": {"mean_cosine_similarity": float(mean), "std": float(std)},
        "settings": {
            "submodel": args.submodel,
            "checkpoint": str(checkpoint),
            "sample_rate": scorer.sample_rate,
            "enable_fusion": False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
