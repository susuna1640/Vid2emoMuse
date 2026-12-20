#!/usr/bin/env python3
"""Score Music2Emotion VA predictions against a fixed DEAM split.

For a GT reference, this accepts exactly one prediction per test song.  For
generated music, pass the corresponding ``manifest.json``: all 378 generated
items (126 songs x 3 fixed seeds) are retained as paired observations.
"""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emusic.config import load_config, project_path
from emusic.data import load_splits, read_annotations, select_rows
from emusic.evaluation import (load_generated_manifest, target_lookup,
                               validate_manifest_split)
from emusic.metrics import va_metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Music2Emotion JSONL produced by infer_music2emotion.py.")
    parser.add_argument(
        "--manifest", type=Path,
        help="Generated-audio manifest.json. Enables strict 3-seed generated-audio scoring.",
    )
    parser.add_argument("--config", default="configs/va_mert.json")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination metrics JSON; refuses to overwrite an existing file.")
    return parser.parse_args()


def song_id_from_audio(value):
    stem = Path(value).stem
    return str(int(stem)) if stem.isdigit() else stem


def load_prediction_records(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                filename = Path(record["audio"]).name
                valence = float(record["valence_norm"])
                arousal = float(record["arousal_norm"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid prediction at {path}:{line_number}") from error
            if not math.isfinite(valence) or not math.isfinite(arousal):
                raise ValueError(f"Non-finite VA prediction for audio {filename}")
            if filename in records:
                raise ValueError(f"Duplicate Music2Emotion prediction for audio {filename}")
            records[filename] = {"valence_norm": valence, "arousal_norm": arousal}
    if not records:
        raise ValueError(f"No predictions found in {path}")
    return records


def load_gt_predictions(path):
    records = {}
    for filename, values in load_prediction_records(path).items():
        song_id = song_id_from_audio(filename)
        if song_id in records:
            raise ValueError(f"Duplicate Music2Emotion prediction for song {song_id}")
        records[song_id] = values
    return records


def generated_result(predictions_path, manifest_path, target_rows):
    manifest = load_generated_manifest(manifest_path)
    metadata = validate_manifest_split(manifest, target_rows, expected_samples_per_song=3)
    predictions = load_prediction_records(predictions_path)
    expected_files = {record["file"] for record in manifest}
    actual_files = set(predictions)
    missing = sorted(expected_files - actual_files)
    extra = sorted(actual_files - expected_files)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {len(missing)} files, e.g. {missing[:5]}")
        if extra:
            details.append(f"unexpected {len(extra)} files, e.g. {extra[:5]}")
        raise ValueError("Prediction/manifest mismatch: " + "; ".join(details))

    targets = target_lookup(target_rows)
    predicted_valence = [predictions[record["file"]]["valence_norm"] for record in manifest]
    predicted_arousal = [predictions[record["file"]]["arousal_norm"] for record in manifest]
    target_valence = [targets[record["song_id"]]["valence_norm"] for record in manifest]
    target_arousal = [targets[record["song_id"]]["arousal_norm"] for record in manifest]
    return {
        "evaluator": "Music2Emotion",
        "evaluation_unit": "generated_audio",
        "split": "test",
        "manifest_file": str(manifest_path.resolve()),
        "prediction_file": str(predictions_path),
        **metadata,
        "metrics": va_metrics(predicted_valence, predicted_arousal,
                              target_valence, target_arousal),
    }


def main():
    args = parse_args()
    predictions_path = args.predictions.resolve()
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Prediction JSONL does not exist: {predictions_path}")
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics file: {output_path}")

    config = load_config(args.config)
    rows = read_annotations(project_path(config["data"]["csv"]))
    splits = load_splits(project_path(config["data"]["splits"]), rows)
    target_rows = select_rows(rows, splits, args.split)
    if args.manifest:
        if args.split != "test":
            raise ValueError("Generated-audio paper evaluation is registered for the test split only")
        result = generated_result(predictions_path, args.manifest, target_rows)
    else:
        predictions = load_gt_predictions(predictions_path)
        target_ids = {row["song_id"] for row in target_rows}
        prediction_ids = set(predictions)
        missing = sorted(target_ids - prediction_ids)
        extra = sorted(prediction_ids - target_ids)
        if missing or extra:
            messages = []
            if missing:
                messages.append(f"missing {len(missing)} songs, e.g. {missing[:10]}")
            if extra:
                messages.append(f"unexpected {len(extra)} songs, e.g. {extra[:10]}")
            raise ValueError("Prediction/split mismatch: " + "; ".join(messages))
        predicted_valence = [predictions[row["song_id"]]["valence_norm"] for row in target_rows]
        predicted_arousal = [predictions[row["song_id"]]["arousal_norm"] for row in target_rows]
        target_valence = [row["valence_norm"] for row in target_rows]
        target_arousal = [row["arousal_norm"] for row in target_rows]
        result = {
            "evaluator": "Music2Emotion",
            "evaluation_unit": "real_audio",
            "split": args.split,
            "songs": len(target_rows),
            "samples": len(target_rows),
            "prediction_file": str(predictions_path),
            "metrics": va_metrics(predicted_valence, predicted_arousal,
                                  target_valence, target_arousal),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
