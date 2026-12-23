#!/usr/bin/env python3
"""Zero-retraining residual_scale diagnostic on the 100-song video test subset."""
import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audiocraft"))


def get_video_test_rows(config):
    from emusic.config import project_path
    from emusic.data import load_splits, read_annotations, select_rows

    rows = read_annotations(project_path(config["data"]["csv"]), require_emotional=False)
    splits = load_splits(project_path(config["data"]["splits"]), rows)
    test_rows = select_rows(rows, splits, "test")
    vid_ids = set(json.loads(Path("/home/lxm/Dataset/splits/video_splits.json").read_text())["test"])
    return [r for r in test_rows if r["song_id"] in vid_ids]


def stage_generate(args):
    import torch
    import torch.nn.functional as F
    import torchaudio
    from audiocraft.data.audio_utils import convert_audio
    from emusic.adapter import VATextAdapter, VAConditioningProvider
    from emusic.config import load_config, project_path
    from emusic.data import check_audio, condition_audio_index
    from emusic.runtime import load_musicgen, seed_everything

    config = load_config(args.config)
    rows = get_video_test_rows(config)
    cond_files = condition_audio_index(
        project_path(config["data"]["audio_dir"]),
        condition_dir=project_path(config["data"]["condition_audio_dir"]),
        condition_suffix=config["data"].get("condition_suffix", "_condition"),
    )
    check_audio(rows, cond_files, label="condition audio")

    device = torch.device("cuda:0")
    model, _ = load_musicgen(config, device, training=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    adapter = VATextAdapter(**ckpt["adapter_settings"]).to(device).eval()
    adapter.load_state_dict(ckpt["adapter"])
    model.lm.condition_provider = VAConditioningProvider(model.lm.condition_provider, adapter)
    model.set_generation_params(
        duration=args.duration, cfg_coef=args.cfg_coef,
        temperature=args.temperature, top_k=args.top_k,
    )

    def load_melody(path):
        wav, sr = torchaudio.load(str(path))
        wav = convert_audio(wav, sr, model.sample_rate, model.audio_channels)
        target_frames = round(args.duration * model.sample_rate)
        if wav.shape[-1] >= target_frames:
            return wav[:, :target_frames]
        return F.pad(wav, (0, target_frames - wav.shape[-1]))

    out_root = Path(args.output_dir)
    ordered = sorted(rows, key=lambda r: (len(r["neutral_caption"]), r["song_id"]))
    for scale in args.scales:
        tag = f"s{scale:.2f}"
        sub_dir = out_root / tag
        sub_dir.mkdir(parents=True, exist_ok=True)
        adapter.residual_scale = float(scale)
        t0 = time.time()
        done = 0
        generated = 0
        for start in range(0, len(ordered), args.batch_size):
            batch = ordered[start:start + args.batch_size]
            todo = [r for r in batch if not (sub_dir / f"{r['song_id']}.wav").is_file()]
            done += len(batch) - len(todo)
            if not todo:
                continue
            prompts = [r["neutral_caption"] for r in todo]
            melodies = [load_melody(cond_files[r["song_id"]]) for r in todo]
            seed_everything(args.seed + start)
            with torch.no_grad():
                attrs, _ = model._prepare_tokens_and_attributes(prompts, None, melody_wavs=melodies)
                for attr, r in zip(attrs, todo):
                    attr.text["va"] = f"{r['valence_norm']},{r['arousal_norm']}"
                tokens = model._generate_tokens(attrs, None)
                wavs = model.generate_audio(tokens).float().cpu()
            for r, wav in zip(todo, wavs):
                torchaudio.save(str(sub_dir / f"{r['song_id']}.wav"), wav, model.sample_rate)
                done += 1
                generated += 1
            rate = generated / max(time.time() - t0, 1e-6)
            print(f"[{tag}] {done}/{len(ordered)} done ({generated} new, {rate:.2f} songs/s)", flush=True)
        print(f"[{tag}] COMPLETE in {time.time() - t0:.1f}s", flush=True)


def read_emopred_csv(path):
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = Path(row["filename"]).stem
            out[sid] = (float(row["pred_valence"]), float(row["pred_arousal"]))
    return out


def stage_score_emo(args):
    from emusic.config import load_config
    from emusic.metrics import va_metrics

    config = load_config(args.config)
    rows = get_video_test_rows(config)
    out_root = Path(args.output_dir)
    base_eval = Path("outputs/va_cf_test_eval")

    ds_ref = {r["song_id"]: (r["valence_norm"], r["arousal_norm"]) for r in rows}
    gt_pred = read_emopred_csv(base_eval / "emopred_gt.csv")
    preds = {
        "gt": gt_pred,
        "neutral": read_emopred_csv(base_eval / "emopred_neutral.csv"),
        "s1.00": read_emopred_csv(base_eval / "emopred_student.csv"),
    }
    for scale in args.scales:
        tag = f"s{scale:.2f}"
        preds[tag] = read_emopred_csv(out_root / f"emopred_{tag}.csv")

    def compute(pmap, rmap):
        pv = [pmap[r["song_id"]][0] for r in rows]
        pa = [pmap[r["song_id"]][1] for r in rows]
        tv = [rmap[r["song_id"]][0] for r in rows]
        ta = [rmap[r["song_id"]][1] for r in rows]
        res = va_metrics(pv, pa, tv, ta)
        res["mae_valence"] = sum(abs(x - y) for x, y in zip(pv, tv)) / len(pv)
        res["mae_arousal"] = sum(abs(x - y) for x, y in zip(pa, ta)) / len(pa)
        res["mean_ccc"] = 0.5 * (res["ccc_valence"] + res["ccc_arousal"])
        return res

    report = {
        "songs": len(rows),
        "vs_dataset_labels": {k: compute(v, ds_ref) for k, v in preds.items()},
        "vs_gt_emopred": {k: compute(v, gt_pred) for k, v in preds.items() if k != "gt"},
    }
    (out_root / "emopred_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved emopred_summary.json", flush=True)


def stage_score_clap_fad(args):
    from frechet_audio_distance import FrechetAudioDistance
    from frechet_audio_distance.clap_score import CLAPScore
    from frechet_audio_distance.utils import load_audio_task
    from emusic.config import load_config, project_path
    from emusic.data import audio_index

    config = load_config(args.config)
    rows = get_video_test_rows(config)
    gt_files = audio_index(project_path(config["data"]["audio_dir"]), exclude_suffix="_condition")
    out_root = Path(args.output_dir)
    base_eval = Path("outputs/va_cf_test_eval")

    sources = {
        "gt": [gt_files[r["song_id"]].resolve() for r in rows],
        "neutral": [(base_eval / "neutral" / f"{r['song_id']}.wav").resolve() for r in rows],
        "s1.00": [(base_eval / "student" / f"{r['song_id']}.wav").resolve() for r in rows],
    }
    for scale in args.scales:
        tag = f"s{scale:.2f}"
        sources[tag] = [(out_root / tag / f"{r['song_id']}.wav").resolve() for r in rows]

    captions = [r["neutral_caption"] for r in rows]
    scorer = CLAPScore(
        ckpt_dir=str(project_path("models/clap").resolve()),
        submodel_name="music_audioset", verbose=False,
        audio_load_worker=4, enable_fusion=False,
    )
    t_emb = scorer.get_text_embeddings(captions)
    clap_res = {}
    for name, paths in sources.items():
        arrs = [load_audio_task(str(p), scorer.sample_rate, 1, dtype="float32") for p in paths]
        a_emb = scorer.get_audio_embeddings(arrs, scorer.sample_rate)
        mean, std = scorer.calculate_clap_score(t_emb, a_emb, batch_size=len(paths))
        clap_res[name] = {"mean": float(mean), "std": float(std)}
        print(f"[CLAP] {name:8s}: {mean:.4f} +/- {std:.4f}", flush=True)

    fad_metric = FrechetAudioDistance(
        ckpt_dir=str(project_path("models/fad-vggish").resolve()),
        model_name="vggish", sample_rate=16000, channels=1,
        use_pca=False, use_activation=False, verbose=False,
    )
    fad_res = {}
    with tempfile.TemporaryDirectory(prefix="fad-gt-100-") as bg_dir:
        for i, p in enumerate(sources["gt"]):
            (Path(bg_dir) / f"{i:06d}.wav").symlink_to(p)
        bg_emb = str(out_root / "fad_gt_100.npy")
        for name, paths in sources.items():
            if name == "gt":
                continue
            with tempfile.TemporaryDirectory(prefix=f"fad-{name}-") as ev_dir:
                for i, p in enumerate(paths):
                    (Path(ev_dir) / f"{i:06d}.wav").symlink_to(p)
                score = fad_metric.score(bg_dir, ev_dir, background_embds_path=bg_emb)
            fad_res[name] = float(score)
            print(f"[FAD]  {name:8s}: {score:.4f}", flush=True)

    emo = json.loads((out_root / "emopred_summary.json").read_text(encoding="utf-8"))
    summary = {"songs": len(rows), "clap": clap_res, "fad": fad_res, "emopred": emo}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE: saved", out_root / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["generate", "score_emo", "score_clap_fad"], required=True)
    p.add_argument("--config", default="configs/va_cf.json")
    p.add_argument("--checkpoint", default="checkpoints/va_cf/best.pt")
    p.add_argument("--scales", type=float, nargs="+", default=[0.15, 0.30])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--duration", type=float, default=15.0)
    p.add_argument("--cfg-coef", type=float, default=3.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=250)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output-dir", default="outputs/va_cf_scale_diag")
    args = p.parse_args()
    if args.stage == "generate":
        stage_generate(args)
    elif args.stage == "score_emo":
        stage_score_emo(args)
    else:
        stage_score_clap_fad(args)


if __name__ == "__main__":
    main()
