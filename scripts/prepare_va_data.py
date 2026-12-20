#!/usr/bin/env python3
"""Validate the existing captions and create exact, disjoint song-level splits."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emusic.config import load_config, project_path
from emusic.data import (audio_index, check_audio, load_splits, make_splits,
                         read_annotations, split_summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/va_kd.json")
    parser.add_argument("--metadata-only", action="store_true",
                        help="Create/check splits without requiring remote audio files locally")
    args = parser.parse_args()
    config = load_config(args.config)
    rows = read_annotations(project_path(config["data"]["csv"]), require_emotional="cf_training" not in config)
    if not args.metadata_only:
        check_audio(rows, audio_index(project_path(config["data"]["audio_dir"])))
    path = project_path(config["data"]["splits"])
    if path.exists():
        splits = load_splits(path, rows)
        if splits["seed"] != config["seed"] or splits["ratios"] != config["data"]["ratios"]:
            raise ValueError("Existing splits use a different seed/ratio; choose a different splits path")
    else:
        splits = make_splits(rows, config["data"]["ratios"], config["seed"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"splits": str(path), "audio_checked": not args.metadata_only,
                      "summary": split_summary(rows, splits)}, indent=2))


if __name__ == "__main__":
    main()
