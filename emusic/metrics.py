"""Small dependency-free metrics for continuous valence/arousal evaluation."""

import math


def _validated_pair(predicted, target):
    if len(predicted) != len(target):
        raise ValueError("Prediction and target sequences must have equal length")
    if len(predicted) < 2:
        raise ValueError("At least two paired observations are required")
    values = [(float(prediction), float(reference))
              for prediction, reference in zip(predicted, target)]
    if not all(math.isfinite(prediction) and math.isfinite(reference)
               for prediction, reference in values):
        raise ValueError("Metrics require finite predictions and targets")
    return values


def _moments(predicted, target):
    values = _validated_pair(predicted, target)
    count = len(values)
    prediction_mean = math.fsum(prediction for prediction, _ in values) / count
    target_mean = math.fsum(reference for _, reference in values) / count
    prediction_variance = math.fsum((prediction - prediction_mean) ** 2
                                    for prediction, _ in values) / count
    target_variance = math.fsum((reference - target_mean) ** 2
                                for _, reference in values) / count
    covariance = math.fsum((prediction - prediction_mean) * (reference - target_mean)
                          for prediction, reference in values) / count
    return values, prediction_mean, target_mean, prediction_variance, target_variance, covariance


def concordance_correlation_coefficient(predicted, target):
    """Population-form CCC used for paired generated-audio/target VA scores."""
    (_, prediction_mean, target_mean, prediction_variance,
     target_variance, covariance) = _moments(predicted, target)
    denominator = prediction_variance + target_variance + (prediction_mean - target_mean) ** 2
    if denominator == 0:
        raise ValueError("CCC is undefined when both paired sequences are identical constants")
    return 2 * covariance / denominator


def root_mean_squared_error(predicted, target):
    """RMSE over paired continuous values."""
    values = _validated_pair(predicted, target)
    return math.sqrt(math.fsum((prediction - reference) ** 2
                               for prediction, reference in values) / len(values))


def pearson_correlation_coefficient(predicted, target):
    """Population-form Pearson correlation for paired continuous values."""
    (_, _, _, prediction_variance, target_variance, covariance) = _moments(predicted, target)
    denominator = math.sqrt(prediction_variance * target_variance)
    if denominator == 0:
        raise ValueError("PCC is undefined for a constant prediction or target sequence")
    return covariance / denominator


def va_metrics(predicted_valence, predicted_arousal, target_valence, target_arousal):
    """Return the six pre-registered VA metrics with stable result keys."""
    return {
        "ccc_valence": concordance_correlation_coefficient(predicted_valence, target_valence),
        "ccc_arousal": concordance_correlation_coefficient(predicted_arousal, target_arousal),
        "rmse_valence": root_mean_squared_error(predicted_valence, target_valence),
        "rmse_arousal": root_mean_squared_error(predicted_arousal, target_arousal),
        "pcc_valence": pearson_correlation_coefficient(predicted_valence, target_valence),
        "pcc_arousal": pearson_correlation_coefficient(predicted_arousal, target_arousal),
    }
