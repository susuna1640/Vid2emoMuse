"""Cache codec tokens, frozen T5 conditions, and optional MusicGen-Melody chroma conditions."""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import project_path
from .runtime import atomic_torch_save


def file_identity(path):
    path = Path(path)
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


class FeatureCache:
    def __init__(self, config, model, audio_files, device, condition_files=None):
        self.model = model
        self.audio_files = audio_files
        self.condition_files = condition_files
        self.device = device
        self.duration = config["data"]["duration"]
        self.has_melody = "self_wav" in model.lm.condition_provider.conditioners
        if self.has_melody and condition_files is None:
            raise ValueError("MusicGen-Melody requires paired condition_files for self_wav")
        self.cache_dir = project_path(config["data"]["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        model_dir = project_path(config["model"]["musicgen"])
        t5_dir = project_path(config["model"]["t5"])
        t5_files = sorted(path for path in t5_dir.iterdir()
                          if path.is_file() and path.suffix in {".bin", ".safetensors", ".json", ".model"})
        self.identity = {
            "version": 3,
            "musicgen": [file_identity(model_dir / name) for name in ("state_dict.bin", "compression_state_dict.bin")],
            "t5": [file_identity(path) for path in t5_files],
            "sample_rate": model.sample_rate,
            "duration": self.duration,
            "text_dim": model.lm.dim,
            "lm_dtype": str(next(model.lm.parameters()).dtype),
            "has_melody": self.has_melody,
            "disable_demucs": bool(config["model"].get("disable_demucs", True)),
        }

    def path_for(self, row):
        identity = dict(self.identity)
        identity.update(
            audio=file_identity(self.audio_files[row["song_id"]]),
            neutral=row["neutral_caption"],
            emotional=row.get("emotional_caption", ""),
        )
        if self.has_melody:
            identity["condition_audio"] = file_identity(self.condition_files[row["song_id"]])
        digest = hashlib.sha1(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:20]
        song_id = row["song_id"]
        return self.cache_dir / f"{song_id}-{digest}.pt"

    def _load_mono_resampled(self, path):
        import torchaudio

        wav, sample_rate = torchaudio.load(str(path))
        wav = wav.mean(dim=0, keepdim=True)
        source_frame_limit = round(self.duration * sample_rate)
        source_valid_frames = min(wav.shape[-1], source_frame_limit)
        if source_valid_frames == 0:
            raise ValueError(f"Empty audio file: {path}")
        valid_seconds = source_valid_frames / sample_rate
        wav = wav[:, :source_valid_frames]
        if sample_rate != self.model.sample_rate:
            wav = torchaudio.functional.resample(wav, sample_rate, self.model.sample_rate)
        num_frames = round(self.duration * self.model.sample_rate)
        valid_frames = min(wav.shape[-1], num_frames)
        wav = F.pad(wav[:, :num_frames], (0, max(0, num_frames - wav.shape[-1])))
        return wav, valid_frames, valid_seconds

    def get(self, row):
        path = self.path_for(row)
        if path.exists():
            return torch.load(path, map_location="cpu")

        wav, valid_frames, valid_seconds = self._load_mono_resampled(self.audio_files[row["song_id"]])
        conditioner = self.model.lm.condition_provider.conditioners["description"]
        emotional_caption = row.get("emotional_caption", "")
        captions = [row["neutral_caption"], emotional_caption] if emotional_caption else [row["neutral_caption"]]
        with torch.no_grad():
            codes, scale = self.model.compression_model.encode(wav[None].to(self.device))
            if scale is not None:
                raise ValueError("Scaled compression models are not supported")
            tokenized = conditioner.tokenize(captions)
            embeddings, masks = conditioner(tokenized)
        text_conditions = []
        for embedding, mask in zip(embeddings, masks):
            length = int(mask.sum().item())
            text_conditions.append(embedding[:length].detach().cpu().float().contiguous())
        valid_steps = max(1, min(codes.shape[-1], math.floor(
            valid_frames / self.model.sample_rate * self.model.frame_rate
        )))
        payload = {
            "song_id": row["song_id"],
            "tokens": codes[0].detach().cpu().long(),
            "neutral": text_conditions[0],
            "valid_steps": valid_steps,
            "valid_seconds": valid_seconds,
        }
        if emotional_caption:
            payload["emotional"] = text_conditions[1]

        if self.has_melody:
            from audiocraft.modules.conditioners import WavCondition

            cond_wav, cond_valid_frames, _ = self._load_mono_resampled(self.condition_files[row["song_id"]])
            melody_conditioner = self.model.lm.condition_provider.conditioners["self_wav"]
            wav_cond = WavCondition(
                cond_wav[None].to(self.device),
                torch.tensor([cond_valid_frames], device=self.device),
                sample_rate=[self.model.sample_rate],
                path=[None],
            )
            with torch.no_grad():
                melody_emb, melody_mask = melody_conditioner(melody_conditioner.tokenize(wav_cond))
            payload["self_wav"] = melody_emb[0].detach().cpu().float().contiguous()
            payload["self_wav_mask"] = melody_mask[0].detach().cpu().bool().contiguous()

        atomic_torch_save(payload, path)
        return payload


def pad_conditions(features, key, device, dtype, mask_key=None):
    length = max(item[key].shape[0] for item in features)
    dim = features[0][key].shape[-1]
    text = torch.zeros(len(features), length, dim, device=device, dtype=dtype)
    mask = torch.zeros(len(features), length, device=device, dtype=torch.bool)
    for i, item in enumerate(features):
        n = item[key].shape[0]
        text[i, :n] = item[key].to(device=device, dtype=dtype)
        if mask_key and mask_key in item:
            mask[i, :n] = item[mask_key].to(device=device, dtype=torch.bool)
        else:
            mask[i, :n] = True
    return text, mask


def prepare_batch(rows, cache, device, dtype):
    features = [cache.get(row) for row in rows]
    tokens = torch.stack([item["tokens"] for item in features]).to(device)
    valid_lengths = torch.tensor([item["valid_steps"] for item in features], device=device)
    valid_seconds = torch.tensor([item["valid_seconds"] for item in features],
                                 device=device, dtype=torch.float64)
    valid_mask = torch.arange(tokens.shape[-1], device=device)[None, :] < valid_lengths[:, None]
    valid_mask = valid_mask[:, None, :].expand_as(tokens)
    va = torch.tensor([[row["valence_norm"], row["arousal_norm"]] for row in rows], device=device)
    batch = {
        "tokens": tokens,
        "valid_mask": valid_mask,
        "valid_steps": valid_lengths,
        "valid_seconds": valid_seconds,
        "va": va,
        "neutral": pad_conditions(features, "neutral", device, dtype),
    }
    if all("emotional" in item for item in features):
        batch["emotional"] = pad_conditions(features, "emotional", device, dtype)
    if all("self_wav" in item for item in features):
        batch["self_wav"] = pad_conditions(features, "self_wav", device, dtype, mask_key="self_wav_mask")
    return batch
