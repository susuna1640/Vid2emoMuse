import unittest

from emusic.metrics import (concordance_correlation_coefficient,
                            pearson_correlation_coefficient,
                            root_mean_squared_error, va_metrics)


class ContinuousMetricTests(unittest.TestCase):
    def test_perfect_predictions_have_expected_scores(self):
        values = [-0.5, 0.0, 0.8]
        self.assertAlmostEqual(concordance_correlation_coefficient(values, values), 1.0)
        self.assertAlmostEqual(pearson_correlation_coefficient(values, values), 1.0)
        self.assertAlmostEqual(root_mean_squared_error(values, values), 0.0)

    def test_ccc_penalizes_mean_shift_that_pcc_does_not(self):
        target = [-0.5, 0.0, 0.5]
        shifted = [value + 0.2 for value in target]
        self.assertAlmostEqual(pearson_correlation_coefficient(shifted, target), 1.0)
        self.assertLess(concordance_correlation_coefficient(shifted, target), 1.0)
        self.assertAlmostEqual(root_mean_squared_error(shifted, target), 0.2)

    def test_validation_rejects_invalid_pairs(self):
        with self.assertRaises(ValueError):
            concordance_correlation_coefficient([0.0], [0.0])
        with self.assertRaises(ValueError):
            root_mean_squared_error([0.0], [0.0, 1.0])
        with self.assertRaises(ValueError):
            pearson_correlation_coefficient([0.0, 0.0], [0.0, 1.0])

    def test_va_metrics_has_all_pre_registered_fields(self):
        result = va_metrics([0.0, 0.5], [0.2, -0.2], [0.0, 0.5], [0.2, -0.2])
        self.assertEqual(set(result), {
            "ccc_valence", "ccc_arousal", "rmse_valence", "rmse_arousal",
            "pcc_valence", "pcc_arousal",
        })


if __name__ == "__main__":
    unittest.main()
