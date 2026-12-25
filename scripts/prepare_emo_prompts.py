#!/usr/bin/env python3
"""Generate deterministic V-A emotion prompts for the 100-video test subset.

Produces two aligned prompt sets under data/va_cf/test_100_prompts/:
  1. prompts_auto_va_100.{json,csv}   -- from Vid2VA (cv5_clip_dyn_2L) OOF predictions (zero leakage)
  2. prompts_target_va_100.{json,csv} -- from dataset ground-truth V-A labels
"""

import csv
import json
from pathlib import Path


def va_to_quadrant(v: float, a: float) -> str:
    if v >= 0.0 and a >= 0.0:
        return "Q1_Happy"
    if v < 0.0 and a >= 0.0:
        return "Q2_Tense"
    if v < 0.0 and a < 0.0:
        return "Q3_Sad"
    return "Q4_Calm"


def va_to_emotion_clause(v: float, a: float) -> str:
    if v >= 0.45:
        v_desc = "bright, joyful, and uplifting"
    elif v >= 0.15:
        v_desc = "warm, pleasant, and positive"
    elif v > -0.15:
        v_desc = "emotionally neutral and balanced"
    elif v > -0.45:
        v_desc = "melancholic, wistful, and slightly dark"
    else:
        v_desc = "dark, somber, and deeply melancholic"

    if a >= 0.45:
        a_desc = "highly energetic, intense, and driving"
    elif a >= 0.15:
        a_desc = "lively, active, and moderately upbeat"
    elif a > -0.15:
        a_desc = "steady and moderate in energy"
    elif a > -0.45:
        a_desc = "calm, relaxed, and gentle"
    else:
        a_desc = "very calm, serene, and tranquil"

    return f"The emotional mood is {v_desc}, with a {a_desc} feel."


def build_prompt(neutral_caption: str, v: float, a: float):
    base = neutral_caption.strip()
    if base and base[-1] not in ".!?":
        base += "."
    clause = va_to_emotion_clause(v, a)
    return clause, f"{base} {clause}" if base else clause


def main():
    root = Path("/home/lxm/Vid2emoMuse")
    ds_root = Path("/home/lxm/Dataset")
    vid_test = set(json.loads((ds_root / "splits/video_splits.json").read_text(encoding="utf-8"))["test"])
    vid2va_oof = json.loads(
        Path("/home/lxm/Vid2VA/runs/cv5_clip_dyn_2L/oof_pred_va.json").read_text(encoding="utf-8")
    )

    rows = []
    with (root / "data/va_cf/annotations.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["song_id"] in vid_test:
                rows.append(r)
    rows.sort(key=lambda r: r["song_id"])
    assert len(rows) == 100, f"Expected 100 video test rows, got {len(rows)}"

    out_dir = root / "data/va_cf/test_100_prompts"
    out_dir.mkdir(parents=True, exist_ok=True)

    auto_records = []
    target_records = []

    for r in rows:
        sid = r["song_id"]
        neutral = r["neutral_caption"].strip()
        tv = float(r["valence_norm"])
        ta = float(r["arousal_norm"])
        av = float(vid2va_oof[sid]["valence_norm"])
        aa = float(vid2va_oof[sid]["arousal_norm"])

        t_clause, t_prompt = build_prompt(neutral, tv, ta)
        a_clause, a_prompt = build_prompt(neutral, av, aa)

        common = {
            "song_id": sid,
            "neutral_caption": neutral,
            "gt_valence_norm": round(tv, 6),
            "gt_arousal_norm": round(ta, 6),
            "video_path": str(ds_root / "videos" / f"{sid}.mp4"),
            "condition_wav_path": str(ds_root / "condition_wav" / f"{sid}_condition.wav"),
            "gt_wav_path": str(ds_root / "target_wav" / f"{sid}.wav"),
        }

        target_records.append({
            **common,
            "source": "target_va",
            "valence_norm": round(tv, 6),
            "arousal_norm": round(ta, 6),
            "quadrant": va_to_quadrant(tv, ta),
            "emo_clause": t_clause,
            "full_prompt": t_prompt,
        })
        auto_records.append({
            **common,
            "source": "vid2va_cv5_clip_dyn_2L_oof",
            "valence_norm": round(av, 6),
            "arousal_norm": round(aa, 6),
            "quadrant": va_to_quadrant(av, aa),
            "emo_clause": a_clause,
            "full_prompt": a_prompt,
        })

    def save_pair(stem: str, records):
        (out_dir / f"{stem}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        fieldnames = list(records[0].keys())
        with (out_dir / f"{stem}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(records)

    save_pair("prompts_auto_va_100", auto_records)
    save_pair("prompts_target_va_100", target_records)

    print(f"Saved 100 auto-VA and 100 target-VA prompts to {out_dir}")
    for tag, recs in [("AUTO-VA", auto_records), ("TARGET-VA", target_records)]:
        counts = {}
        for x in recs:
            counts[x["quadrant"]] = counts.get(x["quadrant"], 0) + 1
        print(f"  [{tag}] quadrant counts: {dict(sorted(counts.items()))}")

    print("\n--- Sample Prompts (first 3 auto-VA) ---")
    for x in auto_records[:3]:
        print(f"[{x['song_id']}] V={x['valence_norm']:+.3f} A={x['arousal_norm']:+.3f} ({x['quadrant']})")
        print(f"  {x['full_prompt']}")


if __name__ == "__main__":
    main()
