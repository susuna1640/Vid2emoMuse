"""Local-only MERT extraction, caching, and feature normalisation."""

import hashlib
import json
import math
from pathlib import Path
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from .config import project_path
from .runtime import atomic_torch_save


def _file_identity(path):
    path = Path(path)
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def local_model_identity(path):
    """Return stable local MERT checkpoint metadata without hashing large weights."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Local MERT directory not found: {path}")
    files = sorted(item for item in path.rglob("*") if item.is_file() and ".git" not in item.parts)
    if not files:
        raise FileNotFoundError(f"Local MERT directory contains no files: {path}")
    return [_file_identity(item) for item in files]


class LocalMERT(nn.Module):
    """Frozen MERT encoder loaded only from the configured local directory."""

    def __init__(self, settings, device):
        super().__init__()
        try:
            from transformers import AutoFeatureExtractor, AutoModel
        except ImportError as error:
            raise ImportError("MERT extraction requires transformers in the genmusic environment") from error
        self.settings = dict(settings)
        self.path = project_path(settings["path"])
        self.identity = local_model_identity(self.path)
        # The processor establishes the expected sampling rate. The model itself
        # receives tensors directly, as does AudioCraft's MERT conditioner.
        self.processor = AutoFeatureExtractor.from_pretrained(
            str(self.path), local_files_only=True, trust_remote_code=True,
        )
        self.sample_rate = int(getattr(self.processor, "sampling_rate", 24000))
        try:
            self.model = AutoModel.from_pretrained(
                str(self.path), local_files_only=True, trust_remote_code=True,
            )
        except OSError:
            # Some locally migrated MERT checkpoints retain a Hub-qualified
            # ``auto_map`` but omit its custom Python files. MERT checkpoints
            # declaring the standard wav2vec2 model type still load from the
            # local config and safetensors through the built-in implementation.
            # Keep this strictly offline; it is a compatibility fallback, not
            # permission to retrieve missing files from Hugging Face.
            warnings.warn(
                "Local MERT custom code is unavailable; using the checkpoint's "
                "offline built-in Transformers implementation.", RuntimeWarning,
            )
            self.model = AutoModel.from_pretrained(
                str(self.path), local_files_only=True, trust_remote_code=False,
            )
        self.model = self.model.to(device).eval()
        self.model.requires_grad_(False)
        self.layer = int(settings.get("layer", -1))
        self.feature_dim = int(getattr(self.model.config, "hidden_size", 0))
        if self.feature_dim < 1:
            raise ValueError("Could not determine MERT hidden_size from its local config")

    @torch.no_grad()
    def extract(self, wav, sample_rate):
        """Extract `[batch, frames, feature_dim]` features from mono waveforms."""
        if wav.ndim != 3 or wav.shape[1] != 1:
            raise ValueError("Expected mono waveforms [batch, 1, frames] for MERT")
        if sample_rate != self.sample_rate:
            import torchaudio
            wav = torchaudio.functional.resample(wav, sample_rate, self.sample_rate)
        output = self.model(wav[:, 0], output_hidden_states=True)
        states = getattr(output, "hidden_states", None)
        if states is None:
            if self.layer not in {-1, 0}:
                raise ValueError("This local MERT model did not return requested hidden states")
            features = output.last_hidden_state
        else:
            features = states[self.layer]
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise RuntimeError("Unexpected MERT feature shape")
        return features.float()


def window_index_range(num_steps, valid_seconds, start, end):
    """Map one physical time interval onto a nonempty discrete frame range.

    MERT frames and MusicGen steps use different sampling grids. They must
    nevertheless share this convention so a Bridge window and its MERT target
    represent the same physical audio segment.
    """
    if num_steps < 1 or valid_seconds <= 0:
        raise ValueError("num_steps and valid_seconds must be positive")
    if start < 0 or end <= start or end > valid_seconds + 1e-8:
        raise ValueError("Window must be a nonempty interval within valid_seconds")
    first = min(num_steps - 1, math.floor(start / valid_seconds * num_steps))
    last = min(num_steps, max(first + 1, math.ceil(end / valid_seconds * num_steps)))
    return first, last


def _window_pool(features, valid_seconds, duration, window_seconds):
    """Pool variable-length MERT frames into fixed non-overlapping time windows."""
    if features.ndim != 2 or features.shape[0] < 1:
        raise ValueError("Expected nonempty MERT features [frames, dimension]")
    if valid_seconds <= 0 or duration <= 0 or window_seconds <= 0:
        raise ValueError("MERT durations and window_seconds must be positive")
    windows = math.ceil(duration / window_seconds)
    pooled = features.new_zeros(windows, features.shape[-1])
    mask = torch.zeros(windows, dtype=torch.bool, device=features.device)
    for index in range(windows):
        start = index * window_seconds
        end = min(start + window_seconds, valid_seconds)
        if end <= start:
            continue
        first, last = window_index_range(features.shape[0], valid_seconds, start, end)
        pooled[index] = features[first:last].mean(dim=0)
        mask[index] = True
    return pooled, mask


class MERTFeatureCache:
    """Cache fixed-window, frozen MERT features independently of MusicGen tokens."""

    def __init__(self, config, audio_files, mert):
        self.audio_files = audio_files
        self.mert = mert
        self.duration = float(config["data"]["duration"])
        settings = config["mert"]
        self.window_seconds = float(settings["window_seconds"])
        self.cache_dir = project_path(settings["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.identity = {
            "version": 1,
            "mert": mert.identity,
            "mert_layer": mert.layer,
            "mert_sample_rate": mert.sample_rate,
            "mert_dim": mert.feature_dim,
            "duration": self.duration,
            "window_seconds": self.window_seconds,
        }

    def path_for(self, row):
        identity = dict(self.identity)
        identity["audio"] = _file_identity(self.audio_files[row["song_id"]])
        digest = hashlib.sha1(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"{row['song_id']}-{digest}.pt"

    def get(self, row):
        path = self.path_for(row)
        if path.exists():
            return torch.load(path, map_location="cpu")
        import torchaudio

        wav, sample_rate = torchaudio.load(str(self.audio_files[row["song_id"]]))
        wav = wav.mean(dim=0, keepdim=True)
        frame_limit = round(self.duration * sample_rate)
        valid_frames = min(wav.shape[-1], frame_limit)
        if valid_frames < 1:
            raise ValueError(f"Empty audio for song {row['song_id']}")
        wav = wav[:, :valid_frames]
        features = self.mert.extract(wav[None].to(next(self.mert.model.parameters()).device), sample_rate)[0]
        valid_seconds = valid_frames / sample_rate
        pooled, mask = _window_pool(features, valid_seconds, self.duration, self.window_seconds)
        payload = {
            "song_id": row["song_id"],
            "mert": pooled.cpu().float().contiguous(),
            "mert_mask": mask.cpu(),
        }
        atomic_torch_save(payload, path)
        return payload


def prepare_mert_batch(rows, cache, device):
    """Load cached MERT targets as a padded batch."""
    features = [cache.get(row) for row in rows]
    length = max(item["mert"].shape[0] for item in features)
    dim = features[0]["mert"].shape[-1]
    values = torch.zeros(len(features), length, dim, device=device, dtype=torch.float32)
    mask = torch.zeros(len(features), length, device=device, dtype=torch.bool)
    for index, item in enumerate(features):
        count = item["mert"].shape[0]
        values[index, :count] = item["mert"].to(device=device, dtype=torch.float32)
        mask[index, :count] = item["mert_mask"].to(device=device, dtype=torch.bool)
    return {"mert": values, "mert_mask": mask}


class MERTNormalizer(nn.Module):
    """Train-split MERT feature normalisation stored with the bridge checkpoint."""

    def __init__(self, mean, std):
        super().__init__()
        if mean.ndim != 1 or std.shape != mean.shape:
            raise ValueError("MERT normalizer mean/std must be matching vectors")
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float().clamp_min(1e-6))

    def forward(self, values):
        return (values - self.mean) / self.std


def fit_mert_normalizer(rows, cache):
    """Fit per-channel moments from train rows only."""
    total = None
    squared = None
    count = 0
    for row in rows:
        item = cache.get(row)
        values = item["mert"].double()
        mask = item["mert_mask"].bool()
        selected = values[mask]
        if selected.numel() == 0:
            continue
        total = selected.sum(0) if total is None else total + selected.sum(0)
        squared = selected.square().sum(0) if squared is None else squared + selected.square().sum(0)
        count += selected.shape[0]
    if count < 2 or total is None or squared is None:
        raise ValueError("Need at least two valid MERT windows to fit normalisation")
    mean = total / count
    variance = (squared / count - mean.square()).clamp_min(1e-12)
    return MERTNormalizer(mean.float(), variance.sqrt().float())
