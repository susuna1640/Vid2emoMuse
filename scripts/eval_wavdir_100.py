#!/usr/bin/env python3
"""Score any 100-song baseline WAV directory with EmoPredictor, CLAP, and VGGish FAD."""

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_rows():
    return json.loads(Path("data/va_cf/test_100_prompts/prompts_target_va_100.json").read_text(encoding="utf-8"))


def resolve_wavs(wav_dir: Path, rows):
    mapping = {}
    missing = []
    for r in rows:
        sid = r["song_id"]
        cands = [
            wav_dir / f"{sid}.wav",
            wav_dir / f"{sid}_output.wav",
            wav_dir / f"{sid}_music.wav",
        ]
        found = next((p for p in cands if p.is_file()), None)
        if found is None:
            missing.append(sid)
        else:
            mapping[sid] = found.resolve()
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} wavs in {wav_dir}, e.g. {missing[:5]}")
    return mapping


def read_emopred_csv(path: Path):
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stem = Path(row["filename"]).stem
            for suf in ("_output", "_music"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
            out[stem] = (float(row["pred_valence"]), float(row["pred_arousal"]))
    return out


def quad_acc(pv, pa, tv, ta):
    hits = sum(1 for a, b, c, d in zip(pv, pa, tv, ta) if (a >= 0.0) == (c >= 0.0) and (b >= 0.0) == (d >= 0.0))
    return hits / max(len(pv), 1)


def stage_score_emo(args):
    from emusic.metrics import va_metrics

    rows = load_rows()
    out_root = Path(args.output_dir)
    base_eval = Path("outputs/va_cf_test_eval")

    ds_ref = {r["song_id"]: (r["gt_valence_norm"], r["gt_arousal_norm"]) for r in rows}
    gt_pred = read_emopred_csv(base_eval / "emopred_gt.csv")
    ev_pred = read_emopred_csv(out_root / f"emopred_{args.name}.csv")

    def compute(pmap, rmap):
        pv = [pmap[r["song_id"]][0] for r in rows]
        pa = [pmap[r["song_id"]][1] for r in rows]
        tv = [rmap[r["song_id"]][0] for r in rows]
        ta = [rmap[r["song_id"]][1] for r in rows]
        res = va_metrics(pv, pa, tv, ta)
        res["mae_valence"] = sum(abs(x - y) for x, y in zip(pv, tv)) / len(pv)
        res["mae_arousal"] = sum(abs(x - y) for x, y in zip(pa, ta)) / len(pa)
        res["mean_ccc"] = 0.5 * (res["ccc_valence"] + res["ccc_arousal"])
        res["emo_acc_4q"] = quad_acc(pv, pa, tv, ta)
        return res

    report = {
        "name": args.name,
        "songs": len(rows),
        "vs_dataset_labels": compute(ev_pred, ds_ref),
        "vs_gt_emopred": compute(ev_pred, gt_pred),
    }
    (out_root / "emopred_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    m = report["vs_dataset_labels"]
    print(
        f"[{args.name}] CCC-V={m['ccc_valence']:.4f} CCC-A={m['ccc_arousal']:.4f} "
        f"Mean={m['mean_ccc']:.4f} RMSE-V={m['rmse_valence']:.4f} RMSE-A={m['rmse_arousal']:.4f} "
        f"PCC-V={m['pcc_valence']:.4f} PCC-A={m['pcc_arousal']:.4f} EmoAcc4Q={m['emo_acc_4q']:.4f}",
        flush=True,
    )


def stage_score_clap_fad(args):
    from frechet_audio_distance import FrechetAudioDistance
    from frechet_audio_distance.clap_score import CLAPScore
    from frechet_audio_distance.utils import load_audio_task
    from emusic.config import project_path

    rows = load_rows()
    out_root = Path(args.output_dir)
    wav_map = resolve_wavs(Path(args.wav_dir), rows)
    gt_paths = [Path(r["gt_wav_path"]).resolve() for r in rows]
    ev_paths = [wav_map[r["song_id"]] for r in rows]
    captions = [r["neutral_caption"] for r in rows]

    scorer = CLAPScore(
        ckpt_dir=str(project_path("models/clap").resolve()),
        submodel_name="music_audioset", verbose=False,
        audio_load_worker=4, enable_fusion=False,
    )
    t_emb = scorer.get_text_embeddings(captions)
    arrs = [load_audio_task(str(p), scorer.sample_rate, 1, dtype="float32") for p in ev_paths]
    a_emb = scorer.get_audio_embeddings(arrs, scorer.sample_rate)
    mean, std = scorer.calculate_clap_score(t_emb, a_emb, batch_size=len(ev_paths))
    print(f"[CLAP] {args.name}: {mean:.4f} +/- {std:.4f}", flush=True)

    fad_metric = FrechetAudioDistance(
        ckpt_dir=str(project_path("models/fad-vggish").resolve()),
        model_name="vggish", sample_rate=16000, channels=1,
        use_pca=False, use_activation=False, verbose=False,
    )
    bg_emb = Path("outputs/va_v3_eval_100/fad_gt_100.npy")
    with tempfile.TemporaryDirectory(prefix="fad-gt-") as bg_dir:
        for i, p in enumerate(gt_paths):
            (Path(bg_dir) / f"{i:06d}.wav").symlink_to(p)
        with tempfile.TemporaryDirectory(prefix=f"fad-{args.name}-") as ev_dir:
            for i, p in enumerate(ev_paths):
                (Path(ev_dir) / f"{i:06d}.wav").symlink_to(p)
            fad_score = float(fad_metric.score(
                bg_dir, ev_dir,
                background_embds_path=str(bg_emb) if bg_emb.is_file() else str(out_root / "fad_gt_100.npy"),
            ))
    print(f"[FAD]  {args.name}: {fad_score:.4f}", flush=True)

    emo = json.loads((out_root / "emopred_summary.json").read_text(encoding="utf-8"))
    summary = {
        "name": args.name,
        "songs": len(rows),
        "clap": {args.name: {"mean": float(mean), "std": float(std)}},
        "fad": {args.name: fad_score},
        "emopred": emo,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE: saved", out_root / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["score_emo", "score_clap_fad"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--wav-dir", required=True)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    if args.stage == "score_emo":
        stage_score_emo(args)
    else:
        stage_score_clap_fad(args)


if __name__ == "__main__":
    main()
