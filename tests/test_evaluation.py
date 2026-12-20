import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from emusic.evaluation import load_generated_manifest, validate_manifest_split
from scripts.evaluate_clap import gt_reference_records
from scripts.evaluate_va_metrics import generated_result


class GeneratedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"song_id": "1", "valence_norm": -0.4, "arousal_norm": 0.2},
            {"song_id": "2", "valence_norm": 0.6, "arousal_norm": -0.3},
        ]

    def make_manifest_and_predictions(self, directory):
        directory = Path(directory)
        manifest = []
        predictions = []
        for row in self.rows:
            for seed in (11, 22, 33):
                filename = f"{row['song_id']}_student_seed{seed}_v+0.000_a+0.000.wav"
                audio_path = directory / filename
                audio_path.touch()
                manifest.append({"file": filename, "song_id": row["song_id"], "seed": seed})
                predictions.append({
                    "audio": str(audio_path),
                    "valence_norm": row["valence_norm"],
                    "arousal_norm": row["arousal_norm"],
                })
        manifest_path = directory / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        prediction_path = directory / "predictions.jsonl"
        prediction_path.write_text("".join(json.dumps(item) + "\n" for item in predictions),
                                   encoding="utf-8")
        return manifest_path, prediction_path

    def test_manifest_requires_three_fixed_seeds_per_split_song(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path, _ = self.make_manifest_and_predictions(temporary)
            metadata = validate_manifest_split(load_generated_manifest(manifest_path), self.rows)
        self.assertEqual(metadata["songs"], 2)
        self.assertEqual(metadata["samples"], 6)
        self.assertEqual(metadata["samples_per_song"], 3)
        self.assertEqual(metadata["seeds"], ["11", "22", "33"])

    def test_generated_va_result_retains_all_seeded_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path, prediction_path = self.make_manifest_and_predictions(temporary)
            result = generated_result(prediction_path, manifest_path, self.rows)
        self.assertEqual(result["evaluation_unit"], "generated_audio")
        self.assertEqual(result["samples"], 6)
        self.assertAlmostEqual(result["metrics"]["rmse_valence"], 0.0)
        self.assertAlmostEqual(result["metrics"]["rmse_arousal"], 0.0)

    def test_generated_va_result_rejects_missing_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path, prediction_path = self.make_manifest_and_predictions(temporary)
            lines = prediction_path.read_text(encoding="utf-8").splitlines()
            prediction_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Prediction/manifest mismatch"):
                generated_result(prediction_path, manifest_path, self.rows)

    def test_gt_clap_records_pair_each_real_test_audio_once(self):
        files = {"1": Path("/tmp/one.wav"), "2": Path("/tmp/two.wav")}
        config = {"data": {"audio_dir": "unused-in-test"}}
        with patch("scripts.evaluate_clap.audio_index", return_value=files), \
                patch("scripts.evaluate_clap.check_audio") as check:
            records = gt_reference_records(config, "test", self.rows)
        check.assert_called_once_with(self.rows, files)
        self.assertEqual(records, [
            {"song_id": "1", "audio_path": Path("/tmp/one.wav").resolve()},
            {"song_id": "2", "audio_path": Path("/tmp/two.wav").resolve()},
        ])


if __name__ == "__main__":
    unittest.main()
