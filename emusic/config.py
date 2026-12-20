"""Configuration shared by the preparation, training and generation commands."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _validate_monitoring_settings(name, settings):
    """Validate optional TensorBoard and early-stopping fields for a stage."""
    if not isinstance(settings.get("tensorboard", False), bool):
        raise ValueError(f"{name}.tensorboard must be boolean")
    patience = settings.get("early_stopping_patience", 0)
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
        raise ValueError(f"{name}.early_stopping_patience must be a non-negative integer")
    min_delta = float(settings.get("early_stopping_min_delta", 0.0))
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError(f"{name}.early_stopping_min_delta must be finite and non-negative")


def _validate_mert_optimization_settings(name, settings):
    """Validate fields shared by the bridge and MERT-adapter training stages."""
    if settings["epochs"] < 1 or settings["batch_size"] < 1:
        raise ValueError(f"{name} epochs and batch_size must be positive")
    if settings["gradient_accumulation"] < 1 or settings["loss_chunk_size"] < 1:
        raise ValueError(f"{name} accumulation and chunk size must be positive")
    if settings["lr"] <= 0 or settings["max_grad_norm"] <= 0:
        raise ValueError(f"{name} lr and max_grad_norm must be positive")
    if settings["smooth_l1_weight"] < 0 or settings["cosine_weight"] < 0:
        raise ValueError(f"{name} MERT loss weights must be non-negative")
    _validate_monitoring_settings(name, settings)


def load_config(path):
    with project_path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    training = config.get("training")
    if training is not None:
        if training["lambda_kd"] < 0:
            raise ValueError("lambda_kd must be non-negative")
        if training["temperature"] <= 0:
            raise ValueError("distillation temperature must be positive")
        if training["gradient_accumulation"] < 1:
            raise ValueError("gradient_accumulation must be at least 1")
        if training["batch_size"] < 1:
            raise ValueError("training.batch_size must be positive")
    elif "cf_training" in config:
        cf = config["cf_training"]
        if cf["epochs"] < 1 or cf["batch_size"] < 1:
            raise ValueError("cf_training epochs and batch_size must be positive")
        if cf["gradient_accumulation"] < 1 or cf["loss_chunk_size"] < 1:
            raise ValueError("cf_training accumulation and chunk size must be positive")
        if cf["lr"] <= 0 or cf["max_grad_norm"] <= 0:
            raise ValueError("cf_training lr and max_grad_norm must be positive")
        if cf["lambda_cf"] < 0:
            raise ValueError("cf_training.lambda_cf must be non-negative")
        if cf["cf_margin"] <= 0:
            raise ValueError("cf_training.cf_margin must be positive")
        if not 0 < cf["cf_min_delta"] <= 1.0:
            raise ValueError("cf_training.cf_min_delta must be in (0, 1]")
        if cf.get("cf_mode", "decoupled") not in {"decoupled", "valence", "arousal", "both"}:
            raise ValueError("cf_training.cf_mode must be decoupled, valence, arousal, or both")
        if cf.get("cf_loss_type", "margin") not in {"margin", "dpo"}:
            raise ValueError("cf_training.cf_loss_type must be margin or dpo")
        if cf.get("cf_beta", 10.0) <= 0:
            raise ValueError("cf_training.cf_beta must be positive")
        _validate_monitoring_settings("cf_training", cf)
    elif "direct_mert_training" not in config:
        raise ValueError("Config requires training, cf_training, or direct_mert_training settings")
    if config["data"]["duration"] <= 0:
        raise ValueError("data.duration must be positive")
    adapter = config["adapter"]
    if any(adapter[key] < 1 for key in ("hidden_dim", "num_layers", "num_heads",
                                        "ffn_multiplier", "max_positions")):
        raise ValueError("Adapter dimensions and layer counts must be positive")
    if adapter["hidden_dim"] % adapter["num_heads"]:
        raise ValueError("adapter.hidden_dim must be divisible by adapter.num_heads")
    if not 0 <= adapter.get("dropout", 0.0) < 1:
        raise ValueError("adapter.dropout must be in [0, 1)")
    emotion_dropout = adapter.get("emotion_dropout")
    if emotion_dropout is not None and not 0 <= emotion_dropout < 1:
        raise ValueError("adapter.emotion_dropout must be in [0, 1)")
    if adapter.get("emotion_num_tokens", 4) < 1 or adapter.get("emotion_mlp_multiplier", 2) < 1:
        raise ValueError("adapter emotion_num_tokens and emotion_mlp_multiplier must be positive")
    if adapter.get("emotion_num_frequencies", 16) < 0:
        raise ValueError("adapter.emotion_num_frequencies must be non-negative")
    if "mert" in config:
        mert = config["mert"]
        if not mert.get("path") or not mert.get("cache_dir"):
            raise ValueError("mert.path and mert.cache_dir are required")
        if float(mert.get("window_seconds", 0)) <= 0:
            raise ValueError("mert.window_seconds must be positive")
        training_names = [name for name in ("mert_training", "direct_mert_training")
                          if name in config]
        if len(training_names) != 1:
            raise ValueError(
                "MERT configuration requires exactly one of mert_training or direct_mert_training"
            )
        mert_training = config[training_names[0]]
        bridge = config.get("bridge")
        if bridge is None:
            raise ValueError("MERT configuration requires bridge")
        if training_names[0] == "mert_training":
            _validate_mert_optimization_settings("bridge", bridge)
        _validate_mert_optimization_settings(training_names[0], mert_training)
        if bridge["hidden_dim"] % bridge["num_heads"]:
            raise ValueError("bridge.hidden_dim must be divisible by bridge.num_heads")
        if any(bridge[key] < 1 for key in ("hidden_dim", "num_heads", "num_layers",
                                           "ffn_multiplier", "max_windows")):
            raise ValueError("Bridge dimensions and layer counts must be positive")
        if not 0 <= bridge["dropout"] < 1:
            raise ValueError("bridge.dropout must be in [0, 1)")
        expected_windows = math.ceil(config["data"]["duration"] / mert["window_seconds"])
        if bridge["max_windows"] != expected_windows:
            raise ValueError("bridge.max_windows must equal ceil(data.duration / mert.window_seconds)")
        if bridge.get("temporal_alignment") != "mert_window_pool":
            raise ValueError("bridge.temporal_alignment must be 'mert_window_pool'")
        if mert_training["lambda_mert"] < 0:
            raise ValueError(f"{training_names[0]}.lambda_mert must be non-negative")
    return config
