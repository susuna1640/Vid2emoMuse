#!/usr/bin/env python3
"""Predict Music2Emotion VA scores for one audio file or a directory of files.

Run this script from the ``m2emo`` environment.  It loads Music2Emotion once,
then writes one JSON object per audio file.  The JSONL records retain both the
predictor's native 1--9 scale and the EMusic [-1, 1] conversion.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


@contextmanager
def music2emotion_workspace(root: Path):
    """Isolate Music2Emotion's temporary ``temp_out`` and ``output`` folders.

    The upstream predictor resolves its chord-model assets relative to the
    current working directory and clears these two temporary folders on every
    ``predict`` call.  Symlinking its read-only assets into a temporary working
    directory preserves that behaviour without touching the checked-out repo.
    """
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="music2emotion-") as temporary:
        workspace = Path(temporary)
        for name in ("inference", "saved_models"):
            source = root / name
            if not source.is_dir():
                raise FileNotFoundError(f"Music2Emotion resource directory is missing: {source}")
            (workspace / name).symlink_to(source, target_is_directory=True)
        os.chdir(workspace)
        try:
            yield
        finally:
            os.chdir(original_cwd)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="One audio file to score.")
    inputs.add_argument("--input-dir", type=Path, help="Directory containing audio files to score.")
    inputs.add_argument(
        "--config", type=Path,
        help="EMusic config used with --split to select exact DEAM audio files.",
    )
    parser.add_argument(
        "--split", choices=("train", "val", "test"),
        help="DEAM split to score; requires --config.",
    )
    parser.add_argument("--glob", default="*.wav", help="Filename pattern for --input-dir (default: *.wav).")
    parser.add_argument("--recursive", action="store_true", help="Search --input-dir recursively.")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSONL file.")
    parser.add_argument(
        "--music2emotion-root", type=Path,
        default=PROJECT_ROOT / "exp_prepare" / "Music2Emotion",
        help="Path to the cloned Music2Emotion repository (default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("saved_models/J_all.ckpt"),
        help="Checkpoint relative to --music2emotion-root, unless absolute.",
    )
    return parser.parse_args()


def resolve_inputs(args):
    if args.config is not None:
        if args.split is None:
            raise ValueError("--split is required with --config")
        from emusic.config import load_config, project_path
        from emusic.data import audio_index, load_splits, read_annotations, select_rows

        config = load_config(args.config)
        rows = read_annotations(project_path(config["data"]["csv"]))
        splits = load_splits(project_path(config["data"]["splits"]), rows)
        selected = select_rows(rows, splits, args.split)
        index = audio_index(project_path(config["data"]["audio_dir"]))
        missing = [row["song_id"] for row in selected if row["song_id"] not in index]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} audio files for split {args.split}, e.g. {missing[:10]}"
            )
        return [index[row["song_id"]].resolve() for row in selected]
    if args.split is not None:
        raise ValueError("--split can only be used with --config")
    if args.input is not None:
        path = args.input.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Input audio does not exist: {path}")
        return [path]
    directory = args.input_dir.resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {directory}")
    files = directory.rglob(args.glob) if args.recursive else directory.glob(args.glob)
    paths = sorted(path.resolve() for path in files if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No files matching {args.glob!r} in {directory}")
    return paths


def main():
    args = parse_args()
    audio_paths = resolve_inputs(args)
    music2emotion_root = args.music2emotion_root.resolve()
    if not music2emotion_root.is_dir():
        raise FileNotFoundError(f"Music2Emotion repository does not exist: {music2emotion_root}")
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else music2emotion_root / args.checkpoint
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Music2Emotion checkpoint does not exist: {checkpoint}")
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing prediction file: {output_path}")

    sys.path.insert(0, str(music2emotion_root))
    from music2emo import Music2emo

    records = []
    with music2emotion_workspace(music2emotion_root):
        predictor = Music2emo(model_weights=str(checkpoint))
        for index, audio_path in enumerate(audio_paths, start=1):
            result = predictor.predict(str(audio_path))
            valence = float(result["valence"])
            arousal = float(result["arousal"])
            record = {
                "audio": str(audio_path),
                "valence_1_9": valence,
                "arousal_1_9": arousal,
                "valence_norm": (valence - 5.0) / 4.0,
                "arousal_norm": (arousal - 5.0) / 4.0,
                "predicted_moods": list(result.get("predicted_moods") or []),
            }
            records.append(record)
            print(f"[{index}/{len(audio_paths)}] {audio_path.name}: "
                  f"V={valence:.3f}, A={arousal:.3f}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} predictions to {output_path}")


if __name__ == "__main__":
    main()
