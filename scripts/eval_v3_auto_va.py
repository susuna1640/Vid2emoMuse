#!/usr/bin/env python3
"""Evaluate Vid2EmoMuse V3 (Auto V-A) using Vid2VA OOF predicted V-A on the 100-video test subset."""

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audiocraft"))


def load_auto_rows():
    p = Path("data/va_cf/test_100_prompts/prompts_auto_va_100.json")
    return json.loads(p.read_text(encoding="utf-8"))


def stage_generate(args):
    import torch
    import torch.nn.functional as F
    import torchaudio
    from audiocraft.data.audio_utils import convert_audio
    from emusic.adapter import NonIntrusiveVAAdapter, VAConditioningProvider
    from emusic.lora import inject_musicgen_lora, load_lora_state_dict
    from emusic.runtime import load_musicgen, seed_everything

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows = load_auto_rows()

    device = torch.device("cuda:0")
    model, _ = load_musicgen(config, device, training=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    inject_musicgen_lora(model, **ckpt["lora_settings"])
    load_lora_state_dict(model, ckpt["lora"])
    adapter = NonIntrusiveVAAdapter(**ckpt["adapter_settings"]).to(device).eval()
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

    sub_dir = Path(args.output_dir) / "wavs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (len(r["neutral_caption"]), r["song_id"]))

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
        melodies = [load_melody(r["condition_wav_path"]) for r in todo]
        seed_everything(args.seed + start)
        with torch.no_grad():
            attrs, _ = model._prepare_tokens_and_attributes(prompts, None, melody_wavs=melodies)
            for attr, r in zip(attrs, todo):
                v_val = r["valence_norm"]
                a_val = r["arousal_norm"]
                attr.text["va"] = f"{v_val},{a_val}"
            tokens = model._generate_tokens(attrs, None)
            wavs = model.generate_audio(tokens).float().cpu()
        for r, wav in zip(todo, wavs):
            sid = r["song_id"]
            torchaudio.save(str(sub_dir / f"{sid}.wav"), wav, model.sample_rate)
            done += 1
            generated += 1
        rate = generated / max(time.time() - t0, 1e-6)
        print(f"[v3_auto_va] {done}/{len(ordered)} done ({generated} new, {rate:.2f} songs/s)", flush=True)
    print(f"[v3_auto_va] COMPLETE in {time.time() - t0:.1f}s", flush=True)


def read_emopred_csv(path):
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = Path(row["filename"]).stem
            out[sid] = (float(row["pred_valence"]), float(row["pred_arousal"]))
    return out


def quad_acc(pv, pa, tv, ta):
    hits = sum(1 for a, b, c, d in zip(pv, pa, tv, ta) if (a >= 0.0) == (c >= 0.0) and (b >= 0.0) == (d >= 0.0))
    return hits / max(len(pv), 1)


def stage_score_emo(args):
    from emusic.metrics import va_metrics

    rows = load_auto_rows()
    out_root = Path(args.output_dir)
    base_eval = Path("outputs/va_cf_test_eval")

    ds_ref = {r["song_id"]: (r["gt_valence_norm"], r["gt_arousal_norm"]) for r in rows}
    auto_ref = {r["song_id"]: (r["valence_norm"], r["arousal_norm"]) for r in rows}
    gt_pred = read_emopred_csv(base_eval / "emopred_gt.csv")
    auto_pred = read_emopred_csv(out_root / "emopred_v3_auto_va.csv")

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
        "name": "v3_auto_va",
        "songs": len(rows),
        "vs_dataset_labels": compute(auto_pred, ds_ref),
        "vs_gt_emopred": compute(auto_pred, gt_pred),
        "vs_input_auto_va": compute(auto_pred, auto_ref),
    }
    (out_root / "emopred_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    m = report["vs_dataset_labels"]
    print(
        f"[v3_auto_va vs GT labels] CCC-V={m['ccc_valence']:.4f} CCC-A={m['ccc_arousal']:.4f} "
        f"Mean={m['mean_ccc']:.4f} RMSE-V={m['rmse_valence']:.4f} RMSE-A={m['rmse_arousal']:.4f} "
        f"PCC-V={m['pcc_valence']:.4f} PCC-A={m['pcc_arousal']:.4f} EmoAcc4Q={m['emo_acc_4q']:.4f}",
        flush=True,
    )


def stage_score_clap_fad(args):
    from frechet_audio_distance import FrechetAudioDistance
    from frechet_audio_distance.clap_score import CLAPScore
    from frechet_audio_distance.utils import load_audio_task
    from emusic.config import project_path

    rows = load_auto_rows()
    out_root = Path(args.output_dir)
    gt_paths = [Path(r["gt_wav_path"]).resolve() for r in rows]
    ev_paths = [(out_root / "wavs" / f"{r['song_id']}.wav").resolve() for r in rows]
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
    print(f"[CLAP] v3_auto_va: {mean:.4f} +/- {std:.4f}", flush=True)

    fad_metric = FrechetAudioDistance(
        ckpt_dir=str(project_path("models/fad-vggish").resolve()),
        model_name="vggish", sample_rate=16000, channels=1,
        use_pca=False, use_activation=False, verbose=False,
    )
    bg_emb = Path("outputs/va_v3_eval_100/fad_gt_100.npy")
    with tempfile.TemporaryDirectory(prefix="fad-gt-") as bg_dir:
        for i, p in enumerate(gt_paths):
            (Path(bg_dir) / f"{i:06d}.wav").symlink_to(p)
        with tempfile.TemporaryDirectory(prefix="fad-autova-") as ev_dir:
            for i, p in enumerate(ev_paths):
                (Path(ev_dir) / f"{i:06d}.wav").symlink_to(p)
            fad_score = float(fad_metric.score(
                bg_dir, ev_dir,
                background_embds_path=str(bg_emb) if bg_emb.is_file() else str(out_root / "fad_gt_100.npy"),
            ))
    print(f"[FAD]  v3_auto_va: {fad_score:.4f}", flush=True)

    emo = json.loads((out_root / "emopred_summary.json").read_text(encoding="utf-8"))
    summary = {
        "name": "v3_auto_va",
        "songs": len(rows),
        "clap": {"v3_auto_va": {"mean": float(mean), "std": float(std)}},
        "fad": {"v3_auto_va": fad_score},
        "emopred": emo,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE: saved", out_root / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["generate", "score_emo", "score_clap_fad"], required=True)
    p.add_argument("--config", default="configs/va_v3_lora.json")
    p.add_argument("--checkpoint", default="checkpoints/va_v3_lora/best.pt")
    p.add_argument("--output-dir", default="outputs/va_v3_auto_va_100")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--duration", type=float, default=15.0)
    p.add_argument("--cfg-coef", type=float, default=3.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=250)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    if args.stage == "generate":
        stage_generate(args)
    elif args.stage == "score_emo":
        stage_score_emo(args)
    else:
        stage_score_clap_fad(args)


if __name__ == "__main__":
    main()
