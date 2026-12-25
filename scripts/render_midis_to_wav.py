#!/usr/bin/env python3
"""Batch-render MIDI files to 32kHz mono WAV (trimmed to max 15s) using FluidR3_GM.sf2."""
import argparse
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def render_one(mid_path: Path, wav_path: Path, sf2: str, max_sec: float, sr: int):
    if wav_path.is_file() and wav_path.stat().st_size > 1024:
        return mid_path.stem, "skip", get_dur(wav_path)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        r1 = subprocess.run(
            ["fluidsynth", "-ni", "-g", "1.0", "-r", str(sr), "-F", tmp.name, sf2, str(mid_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        if r1.returncode != 0:
            raise RuntimeError(f"fluidsynth failed on {mid_path}: {r1.stderr[:200]}")
        r2 = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", tmp.name, "-t", str(max_sec),
             "-ar", str(sr), "-ac", "1", str(wav_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {mid_path}: {r2.stderr[:200]}")
    return mid_path.stem, "ok", get_dur(wav_path)


def get_dur(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--midi-dir", required=True)
    p.add_argument("--wav-dir", required=True)
    p.add_argument("--sf2", default="/usr/share/sounds/sf2/FluidR3_GM.sf2")
    p.add_argument("--max-sec", type=float, default=15.0)
    p.add_argument("--sr", type=int, default=32000)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    midi_dir = Path(args.midi_dir)
    wav_dir = Path(args.wav_dir)
    wav_dir.mkdir(parents=True, exist_ok=True)
    mids = sorted(midi_dir.glob("*.mid"))
    assert mids, f"No .mid files found in {midi_dir}"

    durs = []
    errs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(render_one, m, wav_dir / f"{m.stem}.wav", args.sf2, args.max_sec, args.sr): m
            for m in mids
        }
        for fut in as_completed(futs):
            try:
                _, _, dur = fut.result()
                durs.append(dur)
            except Exception as e:
                errs.append(str(e))
    print(
        f"[{midi_dir.parent.name}] rendered={len(durs)}/{len(mids)} errs={len(errs)} "
        f"dur_min={min(durs):.2f}s dur_avg={sum(durs)/len(durs):.2f}s dur_max={max(durs):.2f}s",
        flush=True,
    )
    if errs:
        for e in errs[:5]:
            print("  ERR:", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
