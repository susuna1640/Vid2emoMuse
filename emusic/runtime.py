"""Load the user's local AudioCraft and T5 checkpoints without duplicating the LM."""

import contextlib
import os
import random
import sys

import torch

from .config import ROOT, project_path


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def precision_dtype(precision, device):
    if device.type == "cpu":
        return torch.float32
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is not supported on this GPU; set model.precision to fp16")
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


def autocast_context(device, dtype):
    if device.type == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def load_musicgen(config, device, training=False):
    sys.path.insert(0, str(ROOT / "audiocraft"))
    from audiocraft.models import MusicGen
    from audiocraft.utils.autocast import TorchAutocast

    model_path = project_path(config["model"]["musicgen"])
    for name in ("state_dict.bin", "compression_state_dict.bin"):
        if not (model_path / name).is_file():
            raise FileNotFoundError(f"Expected AudioCraft checkpoint: {model_path / name}")
    t5_path = project_path(config["model"]["t5"])
    if not t5_path.is_dir():
        raise FileNotFoundError(f"Local T5 directory not found: {t5_path}")
    os.environ["AUDIOCRAFT_T5_PATH"] = str(t5_path)
    if config["model"].get("disable_demucs", True):
        os.environ["AUDIOCRAFT_DISABLE_DEMUCS"] = "1"
    else:
        os.environ.pop("AUDIOCRAFT_DISABLE_DEMUCS", None)
    model = MusicGen.get_pretrained(str(model_path), device=str(device))
    if model.audio_channels != 1:
        raise ValueError("This configuration targets a mono MusicGen checkpoint")
    conditioner_keys = set(model.lm.condition_provider.conditioners.keys())
    if conditioner_keys not in ({"description"}, {"description", "self_wav"}):
        raise ValueError(f"Unsupported MusicGen conditioners: {sorted(conditioner_keys)}")
    dtype = precision_dtype(config["model"]["precision"], device)
    model.lm.to(dtype=dtype).eval().requires_grad_(False)
    model.compression_model.eval().requires_grad_(False)
    description = model.lm.condition_provider.conditioners["description"]
    description.eval()
    description.word_dropout = 0.0
    # T5 is deliberately not a registered submodule in upstream AudioCraft.
    description.t5.eval().requires_grad_(False)
    if "self_wav" in model.lm.condition_provider.conditioners:
        melody_cond = model.lm.condition_provider.conditioners["self_wav"]
        melody_cond.eval().requires_grad_(False)
        # Keep STFT/Chroma buffers in fp32 so bf16/fp16 LM does not break torch.stft.
        if hasattr(melody_cond, "chroma"):
            melody_cond.chroma.to(dtype=torch.float32)
    enabled = device.type == "cuda" and dtype != torch.float32
    description.autocast = TorchAutocast(enabled=enabled, device_type=device.type, dtype=dtype)
    model.autocast = TorchAutocast(enabled=enabled, device_type=device.type, dtype=dtype)
    model.lm.transformer.checkpointing = config["model"].get("checkpointing", "torch") if training else "none"
    return model, dtype


def atomic_torch_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
