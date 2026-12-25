#!/usr/bin/env python3
"""Run VidMuse inference directly on the 100 test videos (no gradio/moviepy/ffmpeg overhead)."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

# Prepend VidMuse's audiocraft BEFORE anything else
sys.path.insert(0, "/home/lxm/VidMuse")

import einops
import torch
import torchaudio
import torchvision.transforms as transforms
from decord import VideoReader, cpu


def adjust_video_duration(video_tensor, duration, target_fps):
    current_duration = video_tensor.shape[1]
    target_duration = int(duration * target_fps)
    if current_duration > target_duration:
        video_tensor = video_tensor[:, :target_duration]
    elif current_duration < target_duration:
        last_frame = video_tensor[:, -1:]
        repeat_times = target_duration - current_duration
        video_tensor = torch.cat((video_tensor, last_frame.repeat(1, repeat_times, 1, 1)), dim=1)
    return video_tensor


def video_read_global(filepath, seek_time=0.0, duration=15, target_fps=2, global_num_frames=32):
    vr = VideoReader(str(filepath), ctx=cpu(0))
    fps = vr.get_avg_fps()
    frame_count = len(vr)

    total_frames_to_read = int(target_fps * duration)
    frame_interval = max(1, int(math.ceil(fps / target_fps)))
    start_frame = int(seek_time * fps)
    end_frame = start_frame + frame_interval * total_frames_to_read
    frame_ids = list(range(start_frame, min(end_frame, frame_count), frame_interval))
    if not frame_ids:
        frame_ids = [0]

    resize_transform = transforms.Resize((224, 224), antialias=True)
    local_frames = vr.get_batch(frame_ids)
    local_frames = torch.from_numpy(local_frames.asnumpy()).permute(0, 3, 1, 2)
    local_frames = torch.stack([resize_transform(frame) for frame in local_frames])
    local_video_tensor = einops.rearrange(local_frames, "t c h w -> c t h w")
    local_video_tensor = adjust_video_duration(local_video_tensor, duration, target_fps)

    global_frame_ids = torch.linspace(0, frame_count - 1, global_num_frames).long()
    global_frames = vr.get_batch(global_frame_ids)
    global_frames = torch.from_numpy(global_frames.asnumpy()).permute(0, 3, 1, 2)
    global_frames = torch.stack([resize_transform(frame) for frame in global_frames])
    global_video_tensor = einops.rearrange(global_frames, "t c h w -> c t h w")
    return local_video_tensor, global_video_tensor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/home/lxm/VidMuse/model")
    p.add_argument("--prompt-json", default="/home/lxm/Vid2emoMuse/data/va_cf/test_100_prompts/prompts_target_va_100.json")
    p.add_argument("--output-dir", default="/home/lxm/Vid2emoMuse/outputs/baselines/vidmuse_100")
    p.add_argument("--duration", type=int, default=15)
    p.add_argument("--top-k", type=int, default=250)
    p.add_argument("--top-p", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cfg-coef", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    from audiocraft.models import VidMuse

    rows = json.loads(Path(args.prompt_json).read_text(encoding="utf-8"))
    wav_dir = Path(args.output_dir) / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading VidMuse from {args.model_path}...", flush=True)
    model = VidMuse.get_pretrained(args.model_path)
    model.set_generation_params(
        duration=args.duration,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        cfg_coef=args.cfg_coef,
    )
    print(f"Loaded VidMuse (sr={model.sample_rate}). Starting {len(rows)} videos...", flush=True)

    t0 = time.time()
    done = 0
    generated = 0
    for idx, r in enumerate(rows):
        sid = r["song_id"]
        out_path = wav_dir / f"{sid}.wav"
        if out_path.is_file():
            done += 1
            continue
        torch.manual_seed(args.seed + idx)
        torch.cuda.manual_seed_all(args.seed + idx)
        local_v, global_v = video_read_global(r["video_path"], duration=args.duration, target_fps=2)
        with torch.no_grad():
            wav = model.generate([local_v, global_v], progress=False, return_tokens=False)
        wav = wav.detach().cpu().float()[0]
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        torchaudio.save(str(out_path), wav, model.sample_rate)
        done += 1
        generated += 1
        if generated == 1 or done % 5 == 0 or done == len(rows):
            rate = generated / max(time.time() - t0, 1e-6)
            print(f"[vidmuse] {done}/{len(rows)} done ({generated} new, {rate:.2f} songs/s)", flush=True)

    print(f"[vidmuse] COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
