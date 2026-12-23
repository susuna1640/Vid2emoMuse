#!/usr/bin/env python3
"""Score generated test sets with EmoPredictor (genmusic env) and CLAP + VGGish FAD (eval env)."""

import argparse
import csv
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emusic.config import load_config, project_path
from emusic.data import audio_index, load_splits, read_annotations, select_rows
from emusic.metrics import va_metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["emopred", "clap_fad"], required=True)
    parser.add_argument("--config", default="configs/va_cf.json")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--eval-dir", default="outputs/va_cf_test_eval")
    parser.add_argument("--modes", nargs="+", default=["neutral", "student"])
    parser.add_argument("--video-splits", default="/home/lxm/Dataset/splits/video_splits.json")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def load_test_rows(config, split, limit):
    rows = read_annotations(project_path(config["data"]["csv"]), require_emotional=False)
    splits = load_splits(project_path(config["data"]["splits"]), rows)
    selected = select_rows(rows, splits, split)
    if limit > 0:
        selected = selected[:limit]
    return selected


def load_video_ids(video_splits_path, split):
    p = Path(video_splits_path)
    if not p.is_file():
        return set()
    data = json.loads(p.read_text(encoding="utf-8"))
    return set(data.get(split, []))


def run_emopred(args, config, rows):

    eval_dir = project_path(args.eval_dir)
    gt_index = audio_index(project_path(config["data"]["audio_dir"]), exclude_suffix=config["data"].get("condition_suffix", "_condition"))
    video_ids = load_video_ids(args.video_splits, args.split)

    # Collect audio path dicts for gt + each mode
    sources = {"gt": {r["song_id"]: gt_index[r["song_id"]] for r in rows}}
    for mode in args.modes:
        mode_dir = eval_dir / mode
        sources[mode] = {r["song_id"]: mode_dir / f"{r['song_id']}.wav" for r in rows}
        missing = [sid for sid, p in sources[mode].items() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} wavs for mode={mode}, e.g. {missing[:5]}")

    # Run EmoPredictor on each source
    import subprocess
    preds = {}
    for name, id2path in sources.items():
        csv_out = eval_dir / f"emopred_{name}.csv"
        with tempfile.TemporaryDirectory(prefix=f"emopred-{name}-") as tmp:
            tmp_dir = Path(tmp)
            for sid, p in id2path.items():
                (tmp_dir / f"{sid}.wav").symlink_to(p.resolve())
            cmd = [
                sys.executable, "/home/lxm/EmoPredictor/evaluate.py",
                "--audio_dir", str(tmp_dir),
                "--output_csv", str(csv_out),
            ]
            subprocess.run(cmd, check=True)
        parsed = {}
        with csv_out.open(encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                sid = Path(rec["filename"]).stem
                parsed[sid] = (float(rec["pred_valence"]), float(rec["pred_arousal"]))
        preds[name] = parsed

    def compute_block(subset_rows, pred_map, ref_map):
        pv = [pred_map[r["song_id"]][0] for r in subset_rows]
        pa = [pred_map[r["song_id"]][1] for r in subset_rows]
        tv = [ref_map[r["song_id"]][0] for r in subset_rows]
        ta = [ref_map[r["song_id"]][1] for r in subset_rows]
        res = va_metrics(pv, pa, tv, ta)
        res["mae_valence"] = sum(abs(x - y) for x, y in zip(pv, tv)) / len(pv)
        res["mae_arousal"] = sum(abs(x - y) for x, y in zip(pa, ta)) / len(pa)
        res["mean_ccc"] = 0.5 * (res["ccc_valence"] + res["ccc_arousal"])
        res["mean_pcc"] = 0.5 * (res["pcc_valence"] + res["pcc_arousal"])
        res["mean_rmse"] = 0.5 * (res["rmse_valence"] + res["rmse_arousal"])
        res["mean_mae"] = 0.5 * (res["mae_valence"] + res["mae_arousal"])
        return res

    label_ref = {r["song_id"]: (r["valence_norm"], r["arousal_norm"]) for r in rows}
    gt_ref = preds["gt"]
    video_rows = [r for r in rows if r["song_id"] in video_ids]

    report = {
        "split": args.split,
        "total_songs": len(rows),
        "video_subset_songs": len(video_rows),
        "vs_dataset_labels": {},
        "vs_gt_emopred": {},
        "video_subset_vs_dataset_labels": {},
        "video_subset_vs_gt_emopred": {},
    }
    for name in ["gt"] + list(args.modes):
        report["vs_dataset_labels"][name] = compute_block(rows, preds[name], label_ref)
        if name != "gt":
            report["vs_gt_emopred"][name] = compute_block(rows, preds[name], gt_ref)
        if len(video_rows) >= 2:
            report["video_subset_vs_dataset_labels"][name] = compute_block(video_rows, preds[name], label_ref)
            if name != "gt":
                report["video_subset_vs_gt_emopred"][name] = compute_block(video_rows, preds[name], gt_ref)

    out_json = eval_dir / "emopred_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved EmoPredictor report:", out_json, flush=True)
    for sec in ("vs_dataset_labels", "vs_gt_emopred"):
        print(f"=== EmoPredictor ({sec}) ===", flush=True)
        for name, m in report[sec].items():
            print(
                f"  {name:10s} | V: rmse={m['rmse_valence']:.4f} mae={m['mae_valence']:.4f} pcc={m['pcc_valence']:.4f} ccc={m['ccc_valence']:.4f} | "
                f"A: rmse={m['rmse_arousal']:.4f} mae={m['mae_arousal']:.4f} pcc={m['pcc_arousal']:.4f} ccc={m['ccc_arousal']:.4f} | "
                f"avg_ccc={m['mean_ccc']:.4f} avg_rmse={m['mean_rmse']:.4f}",
                flush=True,
            )


@contextmanager
def wav_symlink_dir(paths, prefix):
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        d = Path(tmp)
        for idx, p in enumerate(paths):
            (d / f"{idx:06d}.wav").symlink_to(Path(p).resolve())
        yield d


def run_clap_fad(args, config, rows):
    from frechet_audio_distance import FrechetAudioDistance
    from frechet_audio_distance.clap_score import CLAPScore
    from frechet_audio_distance.utils import load_audio_task

    eval_dir = project_path(args.eval_dir)
    gt_index = audio_index(project_path(config["data"]["audio_dir"]), exclude_suffix=config["data"].get("condition_suffix", "_condition"))
    gt_paths = [gt_index[r["song_id"]].resolve() for r in rows]
    captions = [r["neutral_caption"] for r in rows]

    # 1. CLAP
    clap_dir = project_path("models/clap").resolve()
    scorer = CLAPScore(
        ckpt_dir=str(clap_dir), submodel_name="music_audioset", verbose=True,
        audio_load_worker=8, enable_fusion=False,
    )
    text_emb = scorer.get_text_embeddings(captions)
    clap_results = {}
    sources = {"gt": gt_paths}
    for mode in args.modes:
        sources[mode] = [(eval_dir / mode / f"{r['song_id']}.wav").resolve() for r in rows]

    for name, paths in sources.items():
        arrays = [load_audio_task(str(p), scorer.sample_rate, 1, dtype="float32") for p in paths]
        audio_emb = scorer.get_audio_embeddings(arrays, scorer.sample_rate)
        mean, std = scorer.calculate_clap_score(text_emb, audio_emb, batch_size=len(paths))
        clap_results[name] = {"mean": float(mean), "std": float(std)}
        print(f"[CLAP] {name:10s}: mean={mean:.4f} std={std:.4f}", flush=True)

    # 2. VGGish FAD against GT test audio
    fad_dir = project_path("models/fad-vggish/vggish").resolve()
    fad_metric = FrechetAudioDistance(
        ckpt_dir=str(fad_dir), model_name="vggish", sample_rate=16000,
        channels=1, use_pca=False, use_activation=False, verbose=True,
    )
    fad_results = {}
    ref_emb_cache = eval_dir / "fad_gt_ref.npy"
    if ref_emb_cache.exists():
        ref_emb_cache.unlink()
    with wav_symlink_dir(gt_paths, "fad-gt-") as bg_dir:
        for mode in args.modes:
            gen_paths = sources[mode]
            with wav_symlink_dir(gen_paths, f"fad-{mode}-") as gen_dir:
                score = fad_metric.score(
                    str(bg_dir), str(gen_dir),
                    background_embds_path=str(ref_emb_cache),
                )
            fad_results[mode] = float(score)
            print(f"[FAD]  {mode:10s} vs gt: {score:.4f}", flush=True)

    out_json = eval_dir / "clap_fad_report.json"
    payload = {"split": args.split, "songs": len(rows), "clap": clap_results, "fad": fad_results}
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Merge with emopred_report.json if present
    summary = {"clap_fad": payload}
    emo_path = eval_dir / "emopred_report.json"
    if emo_path.is_file():
        summary["emopred"] = json.loads(emo_path.read_text(encoding="utf-8"))
    (eval_dir / "summary_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved unified summary:", eval_dir / "summary_report.json", flush=True)


def main():
    args = parse_args()
    config = load_config(args.config)
    rows = load_test_rows(config, args.split, args.limit)
    if args.stage == "emopred":
        run_emopred(args, config, rows)
    else:
        run_clap_fad(args, config, rows)


if __name__ == "__main__":
    main()
