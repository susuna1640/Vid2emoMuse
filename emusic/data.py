"""Dependency-free DEAM metadata validation, song-level splits and audio lookup."""

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED = (
    "song_id", "valence_norm", "arousal_norm", "neutral_caption",
    "emotional_caption", "duration",
)
REQUIRED_WITHOUT_EMOTIONAL = (
    "song_id", "valence_norm", "arousal_norm", "neutral_caption", "duration",
)
SPLIT_NAMES = ("train", "val", "test")
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


def read_annotations(path, require_emotional=True):
    required = REQUIRED if require_emotional else REQUIRED_WITHOUT_EMOTIONAL
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing CSV fields: " + ", ".join(sorted(missing)))
        rows = list(reader)
    if not rows:
        raise ValueError("The annotation CSV is empty")
    ids = set()
    for row in rows:
        if any(not str(row[key]).strip() for key in required):
            raise ValueError(f"Empty annotation field for song {row.get('song_id')}")
        if not require_emotional and not str(row.get("emotional_caption", "")).strip():
            row["emotional_caption"] = ""
        song_id = row["song_id"].strip()
        if song_id in ids:
            raise ValueError(f"Duplicate song_id: {song_id}; split by original song first")
        ids.add(song_id)
        row["song_id"] = song_id
        for name in ("valence", "arousal"):
            value = float(row[name + "_norm"])
            if not math.isfinite(value) or not -1 <= value <= 1:
                raise ValueError(f"Invalid normalized {name} for song {song_id}")
            row[name + "_norm"] = value
            if name in row and row[name].strip():
                if abs((float(row[name]) - 5) / 4 - value) > 1e-5:
                    raise ValueError(f"Unexpected 1..9 normalization for song {song_id}")
        row["duration"] = float(row["duration"])
        if not math.isfinite(row["duration"]) or row["duration"] <= 0:
            raise ValueError(f"Invalid duration for song {song_id}")
    return rows


def quadrant(row):
    return ("V+" if row["valence_norm"] >= 0 else "V-") + "/" + (
        "A+" if row["arousal_norm"] >= 0 else "A-"
    )


def allocate(total, weights):
    """Largest-remainder rounding with an exact total and deterministic ties."""
    expected = [total * weight / sum(weights) for weight in weights]
    counts = [math.floor(value) for value in expected]
    order = sorted(range(len(weights)), key=lambda i: (-(expected[i] - counts[i]), i))
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return counts


def make_splits(rows, ratios=(0.8, 0.1, 0.1), seed=42):
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-6:
        raise ValueError("Provide three positive split ratios summing to one")
    targets = allocate(len(rows), ratios)
    if min(targets) < 1:
        raise ValueError("Not enough songs for three nonempty splits")
    groups = defaultdict(list)
    for row in rows:
        groups[quadrant(row)].append(row["song_id"])
    rng = random.Random(seed)
    grouped = [sorted(groups[key]) for key in sorted(groups)]
    for group in grouped:
        rng.shuffle(group)
    val_counts = allocate(targets[1], [len(group) for group in grouped])
    remaining = [len(group) - count for group, count in zip(grouped, val_counts)]
    test_counts = allocate(targets[2], remaining)
    result = {name: [] for name in SPLIT_NAMES}
    for group, nv, nt in zip(grouped, val_counts, test_counts):
        result["val"].extend(group[:nv])
        result["test"].extend(group[nv:nv + nt])
        result["train"].extend(group[nv + nt:])
    for values in result.values():
        rng.shuffle(values)
    return {"version": 1, "seed": seed, "ratios": list(ratios), "ids": result}


def validate_splits(splits, rows):
    expected = {row["song_id"] for row in rows}
    seen = set()
    for name in SPLIT_NAMES:
        values = splits["ids"][name]
        if not values or len(values) != len(set(values)) or seen.intersection(values):
            raise ValueError(f"Empty or overlapping song-level split: {name}")
        seen.update(values)
    if seen != expected:
        raise ValueError("Split song IDs do not match the CSV; prepare a new split file")


def load_splits(path, rows):
    with Path(path).open(encoding="utf-8") as handle:
        splits = json.load(handle)
    validate_splits(splits, rows)
    return splits


def select_rows(rows, splits, name):
    index = {row["song_id"]: row for row in rows}
    return [index[song_id] for song_id in splits["ids"][name]]


def audio_index(root, exclude_suffix="_condition"):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Audio directory not found: {root}")
    candidates = defaultdict(list)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            if exclude_suffix and path.stem.endswith(exclude_suffix):
                continue
            stem = str(int(path.stem)) if path.stem.isdigit() else path.stem
            candidates[stem].append(path)
    result = {}
    for song_id, paths in candidates.items():
        paths.sort(key=lambda p: (AUDIO_EXTENSIONS.index(p.suffix.lower()), str(p)))
        if len(paths) > 1 and paths[0].suffix.lower() == paths[1].suffix.lower():
            raise ValueError(f"Ambiguous audio files for song {song_id}: {paths[:2]}")
        result[song_id] = paths[0]
    return result


def condition_audio_index(root, condition_dir=None, condition_suffix="_condition"):
    """Index paired rhythm/melody condition wavs (e.g., ``<song_id>_condition.wav``).

    Supports both audiocraft2222 layouts:
      - condition wavs in the same folder as target wavs (``condition_dir=None``)
      - condition wavs in a dedicated directory (``condition_dir=...``), with or without suffix.
    """
    search_root = Path(condition_dir) if condition_dir is not None else Path(root)
    if not search_root.is_dir():
        raise FileNotFoundError(f"Condition audio directory not found: {search_root}")
    candidates = defaultdict(list)
    for path in search_root.rglob("*"):
        if not (path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS):
            continue
        stem = path.stem
        if condition_suffix and stem.endswith(condition_suffix):
            base = stem[:-len(condition_suffix)]
        elif condition_dir is not None:
            base = stem
        else:
            continue
        key = str(int(base)) if base.isdigit() else base
        candidates[key].append(path)
    result = {}
    for song_id, paths in candidates.items():
        paths.sort(key=lambda p: (AUDIO_EXTENSIONS.index(p.suffix.lower()), str(p)))
        if len(paths) > 1 and paths[0].suffix.lower() == paths[1].suffix.lower():
            raise ValueError(f"Ambiguous condition audio files for song {song_id}: {paths[:2]}")
        result[song_id] = paths[0]
    return result


def check_audio(rows, index, label="audio"):
    missing = [row["song_id"] for row in rows if row["song_id"] not in index]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} {label} files, e.g. {missing[:10]}")


def split_summary(rows, splits):
    return {
        name: {
            "songs": len(selected),
            "quadrants": dict(Counter(quadrant(row) for row in selected)),
            "hours": sum(row["duration"] for row in selected) / 3600,
        }
        for name in SPLIT_NAMES
        for selected in [select_rows(rows, splits, name)]
    }
