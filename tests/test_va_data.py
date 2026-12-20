import csv
import json
import tempfile
import unittest
from pathlib import Path

from emusic.config import ROOT, load_config
from emusic.data import (allocate, audio_index, check_audio, load_splits, make_splits,
                         read_annotations, select_rows, validate_splits)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_annotations(ROOT / "DEAM/deam_annotation.csv")

    def test_real_metadata_and_exact_stratified_splits(self):
        self.assertEqual(len(self.rows), 1262)
        result = make_splits(self.rows)
        self.assertEqual([len(result["ids"][name]) for name in ("train", "val", "test")],
                         [1010, 126, 126])
        validate_splits(result, self.rows)
        self.assertEqual(result, make_splits(self.rows))
        self.assertNotEqual(result["ids"], make_splits(self.rows, seed=43)["ids"])
        for name in ("train", "val", "test"):
            self.assertEqual(len(select_rows(self.rows, result, name)), len(result["ids"][name]))

    def test_overlap_and_dataset_changes_are_rejected(self):
        result = make_splits(self.rows)
        result["ids"]["val"][0] = result["ids"]["train"][0]
        with self.assertRaises(ValueError):
            validate_splits(result, self.rows)
        with self.assertRaises(ValueError):
            validate_splits(make_splits(self.rows), self.rows[:-1])

    def test_saved_splits_match_full_dataset(self):
        splits = load_splits(ROOT / "data/va_kd/splits.json", self.rows)
        self.assertEqual(splits, make_splits(self.rows))

    def test_audio_lookup_and_missing_file_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "0003.mp3").touch()
            (root / "3.wav").touch()
            index = audio_index(root)
            self.assertEqual(index["3"].name, "3.wav")
            check_audio([{"song_id": "3"}], index)
            with self.assertRaises(FileNotFoundError):
                check_audio([{"song_id": "4"}], index)
            (root / "nested").mkdir()
            (root / "nested/3.wav").touch()
            with self.assertRaises(ValueError):
                audio_index(root)

    def test_annotation_validation_preserves_captions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            fields = ["song_id", "valence_norm", "arousal_norm", "neutral_caption",
                      "emotional_caption", "duration"]
            row = dict(zip(fields, ["1", "0.1", "-0.2", "  A piano, with drums.  ",
                                   "An emotional piano piece.", "30"]))
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
            parsed = read_annotations(path)
            self.assertEqual(parsed[0]["neutral_caption"], row["neutral_caption"])
            row["valence_norm"] = "nan"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaises(ValueError):
                read_annotations(path)

    def test_config_and_rounding(self):
        config = load_config("configs/va_kd.json")
        self.assertEqual(config["model"]["musicgen"], "models/musicgen-medium")
        ce_only = load_config("configs/va_ce_only.json")
        self.assertEqual(ce_only["training"]["lambda_kd"], 0.0)
        self.assertEqual(ce_only["training"]["output_dir"], "checkpoints/va_ce_only")
        mert = load_config("configs/va_mert.json")
        self.assertEqual(mert["bridge"]["temporal_alignment"], "mert_window_pool")
        self.assertEqual(mert["bridge"]["max_windows"], 6)
        direct = load_config("configs/va_mert_direct.json")
        self.assertEqual(direct["direct_mert_training"]["output_dir"], "checkpoints/va_mert_direct")
        self.assertNotIn("training", direct)
        invalid = dict(mert)
        invalid["bridge"] = dict(mert["bridge"], max_windows=5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid_mert.json"
            path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)
        self.assertEqual(allocate(1262, [0.8, 0.1, 0.1]), [1010, 126, 126])
        for total in range(3, 50):
            self.assertEqual(sum(allocate(total, [0.8, 0.1, 0.1])), total)


if __name__ == "__main__":
    unittest.main()
