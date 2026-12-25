#!/usr/bin/env python3
"""Compute official ImageBind Video-Audio alignment score (IB Score) on the 100 test videos.

Matches Meta ImageBind's exact preprocessing (16kHz kaldi fbank 128x204, 3x2s audio clips;
224x224 normalized RGB, 5x2s video clips with 2 frames/clip) using decord + torchaudio
without requiring legacy pytorchvideo.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/lxm/ImageBind")

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from decord import VideoReader, cpu
from torchvision import transforms

from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

VISION_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1, 1)
VISION_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1, 1)
AUDIO_MEAN = -4.268
AUDIO_STD = 9.138


def uniform_clip_starts(total_dur: float, clip_dur: float, n_clips: int):
    max_start = max(0.0, total_dur - clip_dur)
    if n_clips <= 1 or max_start <= 1e-6:
        return [0.0] * n_clips
    return [max_start * i / (n_clips - 1) for i in range(n_clips)]


def load_video_clips(video_path: str, max_duration=15.0, clip_duration=2.0, clips_per_video=5):
    vr = VideoReader(str(video_path), ctx=cpu(0))
    fps = float(vr.get_avg_fps()) or 25.0
    n_frames = len(vr)
    total_dur = min(max_duration, n_frames / fps)
    starts = uniform_clip_starts(total_dur, clip_duration, clips_per_video)

    clips = []
    for st in starts:
        en = min(st + clip_duration, total_dur)
        # 2 uniformly subsampled frames per 2s clip (matches UniformTemporalSubsample(2))
        t0 = st
        t1 = st + 0.5 * (en - st)
        idx0 = min(n_frames - 1, max(0, int(round(t0 * fps))))
        idx1 = min(n_frames - 1, max(0, int(round(t1 * fps))))
        arr = vr.get_batch([idx0, idx1]).asnumpy()  # [2, H, W, 3]
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0  # [2, 3, H, W]
        h, w = t.shape[2], t.shape[3]
        scale = 224.0 / min(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
        top = (nh - 224) // 2
        left = (nw - 224) // 2
        t = t[:, :, top : top + 224, left : left + 224]  # [2, 3, 224, 224]
        t = t.permute(1, 0, 2, 3)  # [3, 2, 224, 224]
        t = (t - VISION_MEAN) / VISION_STD
        clips.append(t)
    return torch.stack(clips, dim=0)  # [5, 3, 2, 224, 224]


def waveform2melspec(waveform: torch.Tensor, sample_rate=16000, num_mel_bins=128, target_length=204):
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if waveform.shape[1] < 400:
        waveform = F.pad(waveform, (0, 400 - waveform.shape[1]))
    waveform = waveform - waveform.mean()
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform,
        htk_compat=True,
        sample_frequency=sample_rate,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=num_mel_bins,
        dither=0.0,
        frame_length=25,
        frame_shift=10,
    )
    fbank = fbank.transpose(0, 1)  # [128, T]
    p = target_length - fbank.size(1)
    if p > 0:
        fbank = F.pad(fbank, (0, p), mode="constant", value=0.0)
    elif p < 0:
        fbank = fbank[:, :target_length]
    fbank = fbank.unsqueeze(0)  # [1, 128, 204]
    return (fbank - AUDIO_MEAN) / AUDIO_STD


def load_audio_clips(audio_path: str, max_duration=15.0, sample_rate=16000, clip_duration=2.0, clips_per_video=3):
    wav, sr = torchaudio.load(str(audio_path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=sample_rate)
    max_samples = int(round(max_duration * sample_rate))
    if wav.shape[1] > max_samples:
        wav = wav[:, :max_samples]
    total_dur = wav.shape[1] / float(sample_rate)
    starts = uniform_clip_starts(total_dur, clip_duration, clips_per_video)
    clip_samples = int(round(clip_duration * sample_rate))
    clips = []
    for st in starts:
        s0 = int(round(st * sample_rate))
        seg = wav[:, s0 : s0 + clip_samples]
        if seg.shape[1] < clip_samples:
            seg = F.pad(seg, (0, clip_samples - seg.shape[1]))
        clips.append(waveform2melspec(seg, sample_rate=sample_rate))
    return torch.stack(clips, dim=0)  # [3, 1, 128, 204]


def resolve_wav(wav_dir: Path, sid: str):
    for name in (f"{sid}.wav", f"{sid}_output.wav", f"{sid}_music.wav"):
        p = wav_dir / name
        if p.is_file():
            return p
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="/home/lxm/ImageBind/.checkpoints/imagebind_huge.pth")
    p.add_argument("--prompt-json", default="/home/lxm/Vid2emoMuse/data/va_cf/test_100_prompts/prompts_target_va_100.json")
    p.add_argument("--video-cache", default="/home/lxm/Vid2emoMuse/outputs/imagebind_video_embs_100.pt")
    p.add_argument("--output-json", default="/home/lxm/Vid2emoMuse/outputs/imagebind_summary_100.json")
    p.add_argument("--targets", nargs="*", help="Optional list of name=wav_dir pairs")
    args = p.parse_args()

    rows = json.loads(Path(args.prompt_json).read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"Loading ImageBind Huge from {args.checkpoint} onto {device}...", flush=True)
    model = imagebind_model.imagebind_huge(pretrained=False)
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state)
    del state
    model.eval().to(device)

    # 1. Extract or load cached video embeddings [100, 1024]
    cache_path = Path(args.video_cache)
    if cache_path.is_file():
        v_cache = torch.load(cache_path, map_location="cpu")
        video_embs = v_cache["embs"]
        print(f"Loaded cached video embeddings: {tuple(video_embs.shape)}", flush=True)
    else:
        print(f"Extracting ImageBind video embeddings for {len(rows)} test videos...", flush=True)
        t0 = time.time()
        embs = []
        with torch.no_grad():
            for i, r in enumerate(rows, 1):
                v = load_video_clips(r["video_path"]).unsqueeze(0).to(device)  # [1, 5, 3, 2, 224, 224]
                out = model({ModalityType.VISION: v})[ModalityType.VISION]
                embs.append(F.normalize(out.float(), dim=-1).cpu())
                if i % 20 == 0 or i == len(rows):
                    print(f"  [vision] {i}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True)
        video_embs = torch.cat(embs, dim=0)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"song_ids": [r["song_id"] for r in rows], "embs": video_embs}, cache_path)
        print(f"Saved cached video embeddings to {cache_path}", flush=True)

    # 2. Default targets (auto-detect every completed model directory)
    default_targets = [
        ("gt", "/home/lxm/Dataset/target_wav"),
        ("neutral", "/home/lxm/Vid2emoMuse/outputs/va_cf_test_eval/neutral"),
        ("v3_target_va", "/home/lxm/Vid2emoMuse/outputs/va_v3_eval_100/v3"),
        ("v3_auto_va", "/home/lxm/Vid2emoMuse/outputs/va_v3_auto_va_100/wavs"),
        ("filmcomposer_auto_va", "/home/lxm/Vid2emoMuse/outputs/baselines/filmcomposer_auto_va_100/wavs"),
        ("vidmuse", "/home/lxm/Vid2emoMuse/outputs/baselines/vidmuse_100/wavs"),
        ("video2music", "/home/lxm/Vid2emoMuse/outputs/baselines/video2music_100/wavs"),
        ("cmt", "/home/lxm/Vid2emoMuse/outputs/baselines/cmt_100/wavs"),
        ("abl1_lora_only", "/home/lxm/Vid2emoMuse/outputs/ablations/abl1_lora_only/wavs"),
        ("abl2_adapter_only", "/home/lxm/Vid2emoMuse/outputs/ablations/abl2_adapter_only/wavs"),
        ("abl3_no_rhythm", "/home/lxm/Vid2emoMuse/outputs/ablations/abl3_no_rhythm/wavs"),
        ("abl4_intrusive_lora", "/home/lxm/Vid2emoMuse/outputs/ablations/abl4_intrusive_lora/wavs"),
        ("abl5_joint_tok", "/home/lxm/Vid2emoMuse/outputs/ablations/abl5_joint_tok/wavs"),
    ]
    if args.targets:
        targets = [tuple(x.split("=", 1)) for x in args.targets]
    else:
        targets = default_targets

    out_path = Path(args.output_json)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}

    for name, wdir_str in targets:
        wdir = Path(wdir_str)
        if not wdir.is_dir():
            continue
        paths = [resolve_wav(wdir, r["song_id"]) for r in rows]
        if any(p is None for p in paths):
            present = sum(p is not None for p in paths)
            print(f"[SKIP] {name:22s}: only {present}/{len(rows)} wavs in {wdir}", flush=True)
            continue
        t0 = time.time()
        a_embs = []
        with torch.no_grad():
            for p_wav in paths:
                a = load_audio_clips(str(p_wav)).unsqueeze(0).to(device)  # [1, 3, 1, 128, 204]
                out = model({ModalityType.AUDIO: a})[ModalityType.AUDIO]
                a_embs.append(F.normalize(out.float(), dim=-1).cpu())
        audio_embs = torch.cat(a_embs, dim=0)
        sims = (video_embs * audio_embs).sum(dim=-1).numpy()
        mean_ib = float(np.mean(sims))
        std_ib = float(np.std(sims))
        results[name] = {
            "mean": mean_ib,
            "std": std_ib,
            "mean_x100": mean_ib * 100.0,
            "songs": len(rows),
            "wav_dir": str(wdir),
        }
        print(f"[IB] {name:22s}: {mean_ib:.4f} +/- {std_ib:.4f} (x100: {mean_ib*100:.2f}) [{time.time()-t0:.1f}s]", flush=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"DONE: saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
