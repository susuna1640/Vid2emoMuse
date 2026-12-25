#!/usr/bin/env python3
"""Evaluate zero-retraining Table-1 baselines on the 100-video test subset:
  - vid2emomuse_auto_va: V3 best.pt driven by Vid2VA OOF predicted V-A (zero GT leakage)
  - musicgen_medium_emo_prompt: Frozen MusicGen-Medium driven by neutral_caption + Vid2VA emo prompt
"""

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audiocraft"))


def load_prompt_records(prompt_json):
    return json.loads(Path(prompt_json).read_text(encoding="utf-8"))


def stage_generate(args):
    import torch
    import torch.nn.functional as F
    import torchaudio
    from audiocraft.data.audio_utils import convert_audio
    from emusic.adapter import NonIntrusiveVAAdapter, VAConditioningProvider
    from emusic.lora import inject_musicgen_lora, load_lora_state_dict
    from emusic.runtime import load_musicgen, seed_everything

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    records = load_prompt_records(args.prompts)

    device = torch.device("cuda:0")
    if args.mode == "musicgen_medium_emo_prompt":
        config["model"]["musicgen"] = args.musicgen_medium_dir
        model, _ = load_musicgen(config, device, training=False)
        model.set_generation_params(
            duration=args.duration, cfg_coef=args.cfg_coef,
            temperature=args.temperature, top_k=args.top_k,
        )
    elif args.mode == "vid2emomuse_auto_va":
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
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    def load_melody(path):
        wav, sr = torchaudio.load(str(path))
        wav = convert_audio(wav, sr, model.sample_rate, model.audio_channels)
        target_frames = round(args.duration * model.sample_rate)
        if wav.shape[-1] >= target_frames:
            return wav[:, :target_frames]
        return F.pad(wav, (0, target_frames - wav.shape[-1]))

    sub_dir = Path(args.output_dir) / "wavs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (len(r["neutral_caption"]), r["song_id"]))

    t0 = time.time()
    done = 0
    generated = 0
    for start in range(0, len(ordered), args.batch_size):
        batch = ordered[start:start + args.batch_size]
        todo = [r for r in batch if not (sub_dir / f"{r['song_id']}.wav").is_file()]
        done += len(batch) - len(todo)
        if not todo:
            continue
        seed_everything(args.seed + start)
        with torch.no_grad():
            if args.mode == "musicgen_medium_emo_prompt":
                prompts = [r["full_prompt"] for r in todo]
                wavs = model.generate(prompts).float().cpu()
            else:
                prompts = [r["neutral_caption"] for r in todo]
                melodies = [load_melody(r["condition_wav_path"]) for r in todo]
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
        print(f"[{args.mode}] {done}/{len(ordered)} done ({generated} new, {rate:.2f} songs/s)", flush=True)
    print(f"[{args.mode}] COMPLETE in {time.time() - t0:.1f}s", flush=True)


def read_emopred_csv(path):
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = Path(row["filename"]).stem
            out[sid] = (float(row["pred_valence"]), float(row["pred_arousal"]))
    return out


def quad_acc(pv, pa, tv, ta):
    hits = 0
    for a, b, c, d in zip(pv, pa, tv, ta):
        if (a >= 0.0) == (c >= 0.0) and (b >= 0.0) == (d >= 0.0):
            hits += 1
    return hits / max(len(pv), 1)


def stage_score_emo(args):
    from emusic.metrics import va_metrics

    records = load_prompt_records(args.prompts)
    out_root = Path(args.output_dir)
    base_eval = Path("outputs/va_cf_test_eval")

    ds_ref = {r["song_id"]: (r["gt_valence_norm"], r["gt_arousal_norm"]) for r in records}
    gt_pred = read_emopred_csv(base_eval / "emopred_gt.csv")
    cur_pred = read_emopred_csv(out_root / f"emopred_{args.mode}.csv")

    def compute(pmap, rmap):
        pv = [pmap[r["song_id"]][0] for r in records]
        pa = [pmap[r["song_id"]][1] for r in records]
        tv = [rmap[r["song_id"]][0] for r in records]
        ta = [rmap[r["song_id"]][1] for r in records]
        res = va_metrics(pv, pa, tv, ta)
        res["mae_valence"] = sum(abs(x - y) for x, y in zip(pv, tv)) / len(pv)
        res["mae_arousal"] = sum(abs(x - y) for x, y in zip(pa, ta)) / len(pa)
        res["mean_ccc"] = 0.5 * (res["ccc_valence"] + res["ccc_arousal"])
        res["emo_acc_4q"] = quad_acc(pv, pa, tv, ta)
        return res

    report = {
        "mode": args.mode,
        "songs": len(records),
        "vs_dataset_labels": {
            "gt": compute(gt_pred, ds_ref),
            args.mode: compute(cur_pred, ds_ref),
        },
        "vs_gt_emopred": {
            args.mode: compute(cur_pred, gt_pred),
        },
    }
    (out_root / "emopred_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    m = report["vs_dataset_labels"][args.mode]
    print(
        f"[{args.mode}] EmoPred: CCC-V={m['ccc_valence']:.4f} CCC-A={m['ccc_arousal']:.4f} "
        f"MeanCCC={m['mean_ccc']:.4f} RMSE-V={m['rmse_valence']:.4f} RMSE-A={m['rmse_arousal']:.4f} "
        f"PCC-V={m['pcc_valence']:.4f} PCC-A={m['pcc_arousal']:.4f} EmoAcc4Q={m['emo_acc_4q']:.4f}",
        flush=True,
    )


def stage_score_clap_fad(args):
    from frechet_audio_distance import FrechetAudioDistance
    from frechet_audio_distance.clap_score import CLAPScore
    from frechet_audio_distance.utils import load_audio_task
    from emusic.config import project_path

    records = load_prompt_records(args.prompts)
    out_root = Path(args.output_dir)

    gt_paths = [Path(r["gt_wav_path"]).resolve() for r in records]
    ev_paths = [(out_root / "wavs" / f"{r['song_id']}.wav").resolve() for r in records]
    captions = [r["neutral_caption"] for r in records]

    scorer = CLAPScore(
        ckpt_dir=str(project_path("models/clap").resolve()),
        submodel_name="music_audioset", verbose=False,
        audio_load_worker=4, enable_fusion=False,
    )
    t_emb = scorer.get_text_embeddings(captions)
    arrs = [load_audio_task(str(p), scorer.sample_rate, 1, dtype="float32") for p in ev_paths]
    a_emb = scorer.get_audio_embeddings(arrs, scorer.sample_rate)
    mean, std = scorer.calculate_clap_score(t_emb, a_emb, batch_size=len(ev_paths))
    clap_res = {args.mode: {"mean": float(mean), "std": float(std)}}
    print(f"[CLAP] {args.mode}: {mean:.4f} +/- {std:.4f}", flush=True)

    fad_metric = FrechetAudioDistance(
        ckpt_dir=str(project_path("models/fad-vggish").resolve()),
        model_name="vggish", sample_rate=16000, channels=1,
        use_pca=False, use_activation=False, verbose=False,
    )
    bg_emb = Path("outputs/va_v3_eval_100/fad_gt_100.npy")
    with tempfile.TemporaryDirectory(prefix="fad-gt-") as bg_dir:
        for i, p in enumerate(gt_paths):
            (Path(bg_dir) / f"{i:06d}.wav").symlink_to(p)
        with tempfile.TemporaryDirectory(prefix=f"fad-{args.mode}-") as ev_dir:
            for i, p in enumerate(ev_paths):
                (Path(ev_dir) / f"{i:06d}.wav").symlink_to(p)
            score = fad_metric.score(
                bg_dir, ev_dir,
                background_embds_path=str(bg_emb) if bg_emb.is_file() else str(out_root / "fad_gt_100.npy"),
            )
    fad_res = {args.mode: float(score)}
    print(f"[FAD]  {args.mode}: {score:.4f}", flush=True)

    emo = json.loads((out_root / "emopred_summary.json").read_text(encoding="utf-8"))
    summary = {"mode": args.mode, "songs": len(records), "clap": clap_res, "fad": fad_res, "emopred": emo}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE: saved", out_root / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["generate", "score_emo", "score_clap_fad"], required=True)
    p.add_argument("--mode", choices=["vid2emomuse_auto_va", "musicgen_medium_emo_prompt"], required=True)
    p.add_argument("--prompts", default="data/va_cf/test_100_prompts/prompts_auto_va_100.json")
    p.add_argument("--config", default="configs/va_v3_lora.json")
    p.add_argument("--checkpoint", default="checkpoints/va_v3_lora/best.pt")
    p.add_argument("--musicgen-medium-dir", default="/home/lxm/EMusic/models/musicgen-medium")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, default=4)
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
