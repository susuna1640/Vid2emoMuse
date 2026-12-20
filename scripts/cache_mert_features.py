#!/usr/bin/env python3
"""Cache local frozen-MERT window features for all annotated songs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/va_mert.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import torch
    from tqdm import tqdm

    from emusic.config import load_config, project_path
    from emusic.data import audio_index, check_audio, read_annotations
    from emusic.mert import LocalMERT, MERTFeatureCache

    config = load_config(args.config)
    device = torch.device(args.device)
    rows = read_annotations(project_path(config["data"]["csv"]))
    files = audio_index(project_path(config["data"]["audio_dir"]))
    check_audio(rows, files)
    mert = LocalMERT(config["mert"], device)
    cache = MERTFeatureCache(config, files, mert)
    for row in tqdm(rows, desc="MERT feature windows"):
        cache.get(row)
    print(f"Cached {len(rows)} songs in {cache.cache_dir}")


if __name__ == "__main__":
    main()
