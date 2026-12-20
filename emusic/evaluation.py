"""Strict input handling shared by the paper-evaluation commands."""

import json
from collections import Counter, defaultdict
from pathlib import Path


def load_generated_manifest(path):
    """Load generated audio records and resolve paths relative to the manifest."""
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        entries = json.load(handle)
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Manifest must be a non-empty JSON list: {path}")

    records = []
    filenames = set()
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry {index} is not an object")
        try:
            filename = str(entry["file"])
            song_id = str(entry["song_id"])
        except KeyError as error:
            raise ValueError(f"Manifest entry {index} is missing {error.args[0]!r}") from error
        if Path(filename).name != filename:
            raise ValueError(f"Manifest entry {index} must use an audio filename, not a path")
        if filename in filenames:
            raise ValueError(f"Duplicate manifest filename: {filename}")
        if Path(filename).suffix.lower() != ".wav":
            raise ValueError(f"Manifest entry {index} is not a WAV file: {filename}")
        audio_path = (path.parent / filename).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Manifest audio does not exist: {audio_path}")
        filenames.add(filename)
        records.append({**entry, "file": filename, "song_id": song_id, "audio_path": audio_path})
    return records


def validate_manifest_split(records, target_rows, expected_samples_per_song=3):
    """Ensure a generated manifest exactly covers the selected DEAM songs."""
    targets = {str(row["song_id"]) for row in target_rows}
    grouped = defaultdict(list)
    for record in records:
        grouped[record["song_id"]].append(record)
    present = set(grouped)
    missing = sorted(targets - present)
    extra = sorted(present - targets)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {len(missing)} songs, e.g. {missing[:10]}")
        if extra:
            details.append(f"unexpected {len(extra)} songs, e.g. {extra[:10]}")
        raise ValueError("Manifest/split mismatch: " + "; ".join(details))

    counts = {song_id: len(items) for song_id, items in grouped.items()}
    if expected_samples_per_song is not None and any(
            count != expected_samples_per_song for count in counts.values()):
        bad = [(song_id, count) for song_id, count in counts.items()
               if count != expected_samples_per_song]
        raise ValueError(
            f"Expected {expected_samples_per_song} generated samples per song; got {bad[:10]}"
        )
    unique_counts = sorted(set(counts.values()))
    if len(unique_counts) != 1:
        raise ValueError(f"Each song must have the same number of generated samples: {unique_counts}")

    seed_groups = {
        song_id: tuple(sorted(str(item["seed"]) for item in items if "seed" in item))
        for song_id, items in grouped.items()
    }
    if any(len(seeds) != len(grouped[song_id]) for song_id, seeds in seed_groups.items()):
        raise ValueError("Every manifest entry must record its generation seed")
    reference_seeds = next(iter(seed_groups.values()))
    if any(seeds != reference_seeds for seeds in seed_groups.values()):
        raise ValueError("Every song must use the same fixed seed set")
    if len(set(reference_seeds)) != len(reference_seeds):
        raise ValueError("Each song must contain each generation seed at most once")

    return {
        "songs": len(targets),
        "samples": len(records),
        "samples_per_song": unique_counts[0],
        "seeds": list(reference_seeds),
    }


def target_lookup(target_rows):
    """Map a selected DEAM split's song IDs to its normalized VA labels."""
    return {
        str(row["song_id"]): {
            "valence_norm": float(row["valence_norm"]),
            "arousal_norm": float(row["arousal_norm"]),
        }
        for row in target_rows
    }


def count_by_song(records):
    """Return a deterministic count map for result metadata and diagnostics."""
    return dict(sorted(Counter(record["song_id"] for record in records).items()))
