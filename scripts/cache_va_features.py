#!/usr/bin/env python3
"""Optional one-time cache of frozen audio tokens and text conditions."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/va_kd.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    import torch
    from tqdm import tqdm
    from emusic.config import load_config, project_path
    from emusic.data import read_annotations, audio_index, check_audio
    from emusic.features import FeatureCache
    from emusic.runtime import load_musicgen

    config = load_config(args.config)
    rows = read_annotations(project_path(config["data"]["csv"]))
    files = audio_index(project_path(config["data"]["audio_dir"]))
    check_audio(rows, files)
    device = torch.device(args.device)
    model, _ = load_musicgen(config, device)
    cache = FeatureCache(config, model, files, device)
    for row in tqdm(rows, desc="Audio tokens + T5 conditions"):
        cache.get(row)
    print(f"Cached {len(rows)} songs in {cache.cache_dir}")


if __name__ == "__main__":
    main()
