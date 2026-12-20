"""Unit tests for Route B: standard CE + decoupled counterfactual VA contrast."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emusic.adapter import VATextAdapter
from emusic.config import load_config
from emusic.engine import evaluate_counterfactual, student_counterfactual_losses
from emusic.features import prepare_batch
from emusic.losses import counterfactual_contrastive_loss, sample_counterfactual_va


class CounterfactualVATests(unittest.TestCase):
    def test_sample_counterfactual_va_respects_min_delta_and_decoupling(self):
        va = torch.tensor([
            [0.0, 0.0],
            [-1.0, 1.0],
            [0.6, -0.7],
            [-0.4, 0.3],
            [1.0, -1.0],
            [0.2, -0.2],
        ])
        gen = torch.Generator().manual_seed(123)
        cf_v, dims_v = sample_counterfactual_va(va, min_delta=0.5, mode="valence", generator=gen)
        self.assertTrue(bool((dims_v == 0).all()))
        self.assertTrue(bool(((cf_v[:, 0] - va[:, 0]).abs() >= 0.5 - 1e-6).all()))
        torch.testing.assert_close(cf_v[:, 1], va[:, 1])
        self.assertTrue(bool(((cf_v >= -1.0) & (cf_v <= 1.0)).all()))

        cf_a, dims_a = sample_counterfactual_va(va, min_delta=0.5, mode="arousal", generator=gen)
        self.assertTrue(bool((dims_a == 1).all()))
        self.assertTrue(bool(((cf_a[:, 1] - va[:, 1]).abs() >= 0.5 - 1e-6).all()))
        torch.testing.assert_close(cf_a[:, 0], va[:, 0])

        cf_dec, dims_dec = sample_counterfactual_va(va, min_delta=0.5, mode="decoupled", generator=gen)
        for i in range(va.shape[0]):
            if int(dims_dec[i]) == 0:
                self.assertGreaterEqual(abs(float(cf_dec[i, 0] - va[i, 0])), 0.5 - 1e-6)
                self.assertEqual(float(cf_dec[i, 1]), float(va[i, 1]))
            else:
                self.assertEqual(float(cf_dec[i, 0]), float(va[i, 0]))
                self.assertGreaterEqual(abs(float(cf_dec[i, 1] - va[i, 1])), 0.5 - 1e-6)

        det_v, _ = sample_counterfactual_va(va, min_delta=0.5, mode="valence", deterministic=True)
        self.assertTrue(bool(((det_v[:, 0] - va[:, 0]).abs() >= 1.0 - 1e-6).all()))
        torch.testing.assert_close(det_v[:, 1], va[:, 1])

    def test_margin_hinge_gradients_and_bounded_saturation(self):
        pos = torch.tensor(3.50, requires_grad=True)
        neg = torch.tensor(3.52, requires_grad=True)
        res = counterfactual_contrastive_loss(pos, neg, margin=0.05, loss_type="margin")
        self.assertAlmostEqual(float(res["cf_loss"]), 0.03, places=6)
        self.assertEqual(float(res["margin_satisfied"]), 0.0)
        res["cf_loss"].backward()
        # Active hinge pulls pos down (+1 grad) and pushes neg up (-1 grad).
        self.assertAlmostEqual(float(pos.grad), 1.0, places=6)
        self.assertAlmostEqual(float(neg.grad), -1.0, places=6)

        # Once neg - pos >= margin, repulsion stops completely (zero gradients).
        pos2 = torch.tensor(3.40, requires_grad=True)
        neg2 = torch.tensor(3.50, requires_grad=True)
        res2 = counterfactual_contrastive_loss(pos2, neg2, margin=0.05, loss_type="margin")
        self.assertEqual(float(res2["cf_loss"]), 0.0)
        self.assertEqual(float(res2["margin_satisfied"]), 1.0)
        res2["cf_loss"].backward()
        self.assertEqual(float(pos2.grad), 0.0)
        self.assertEqual(float(neg2.grad), 0.0)

    def test_counterfactual_training_and_evaluation_without_emotional_captions(self):
        torch.manual_seed(0)

        class FrozenDummyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(7, 12)
                self.output = nn.Linear(12, 7)
                self.requires_grad_(False)

            def compute_predictions(self, tokens, attributes, conditions, return_hidden=False):
                assert attributes == []
                text, text_mask = conditions["description"]
                pooled = text.sum(1) / text_mask.sum(1, keepdim=True).clamp_min(1)
                hidden = self.embedding(tokens[:, 0]) + pooled[:, None]
                logits = self.output(hidden)[:, None]
                mask = torch.ones_like(tokens, dtype=torch.bool)
                mask[:, :, -1] = False
                return SimpleNamespace(
                    logits=logits.masked_fill(~mask.unsqueeze(-1), float("nan")),
                    mask=mask,
                )

        class NeutralOnlyCache:
            def __init__(self):
                self.items = {
                    "s1": {
                        "tokens": torch.tensor([[1, 2, 3, 4]]),
                        "neutral": torch.randn(3, 12),
                        "emotional": torch.full((3, 12), float("nan")),
                        "valid_steps": 4,
                        "valid_seconds": 4.0,
                    },
                    "s2": {
                        "tokens": torch.tensor([[4, 3, 2, 1]]),
                        "neutral": torch.randn(4, 12),
                        "emotional": torch.full((4, 12), float("nan")),
                        "valid_steps": 4,
                        "valid_seconds": 4.0,
                    },
                }

            def get(self, row):
                return self.items[row["song_id"]]

        rows = [
            {"song_id": "s1", "valence_norm": 0.7, "arousal_norm": -0.6},
            {"song_id": "s2", "valence_norm": -0.8, "arousal_norm": 0.7},
        ]
        device = torch.device("cpu")
        model = SimpleNamespace(lm=FrozenDummyLM())
        adapter = VATextAdapter(
            text_dim=12, hidden_dim=8, num_layers=2, num_heads=2,
            ffn_multiplier=2, max_positions=16, dropout=0.1,
            emotion_num_tokens=4, emotion_num_frequencies=8,
        )
        settings = {
            "lambda_cf": 0.5,
            "cf_margin": 0.05,
            "cf_min_delta": 0.5,
            "cf_mode": "decoupled",
            "cf_loss_type": "margin",
            "cf_beta": 10.0,
            "loss_chunk_size": 4,
        }
        cache = NeutralOnlyCache()
        batch = prepare_batch(rows, cache, device, torch.float32)
        opt = torch.optim.AdamW(adapter.parameters(), lr=1e-2)
        gen = torch.Generator().manual_seed(7)

        # Verify finite loss and gradients reaching BOTH V and A encoders (emotional is NaN, proving it is unused).
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            values = student_counterfactual_losses(model, adapter, batch, settings, generator=gen)
            self.assertTrue(bool(torch.isfinite(values["loss"])))
            values["loss"].backward()
            if step < 2:
                opt.step()

        v_grad = sum(float(p.grad.abs().sum()) for p in adapter.valence_encoder.parameters() if p.grad is not None)
        a_grad = sum(float(p.grad.abs().sum()) for p in adapter.arousal_encoder.parameters() if p.grad is not None)
        self.assertGreater(v_grad, 0.0)
        self.assertGreater(a_grad, 0.0)
        self.assertTrue(all(p.grad is None for p in model.lm.parameters()))

        report = evaluate_counterfactual(
            model, adapter, [rows], cache, device, torch.float32,
            {"cf_training": settings, "seed": 42}, all_rows=rows,
        )
        self.assertEqual(set(report), {"student", "neutral", "shuffled_va"})
        for key in ("ce", "cf_valence_ce", "cf_arousal_ce", "valence_gap", "arousal_gap", "cf_loss", "loss"):
            self.assertIn(key, report["student"])

    def test_va_cf_config_loads_and_validates(self):
        cfg = load_config("configs/va_cf.json")
        self.assertEqual(cfg["adapter"]["num_layers"], 6)
        self.assertEqual(cfg["cf_training"]["lambda_cf"], 0.5)
        self.assertEqual(cfg["cf_training"]["cf_mode"], "decoupled")


    def test_melody_dual_conditions_and_condition_audio_indexing(self):
        import os
        import tempfile
        from emusic.adapter import VAConditioningProvider
        from emusic.data import audio_index, condition_audio_index

        # 1. Paired *_condition.wav indexing in both single-dir and split-dir layouts
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "d100_1.wav").write_bytes(b"a")
            (root / "d100_1_condition.wav").write_bytes(b"b")
            (root / "d101_1.wav").write_bytes(b"c")
            (root / "d101_1_condition.wav").write_bytes(b"d")
            targets = audio_index(root)
            conds = condition_audio_index(root)
            self.assertEqual(set(targets.keys()), {"d100_1", "d101_1"})
            self.assertEqual(set(conds.keys()), {"d100_1", "d101_1"})
            self.assertTrue(conds["d100_1"].name.endswith("_condition.wav"))

        # 2. AUDIOCRAFT_DISABLE_DEMUCS=1 ChromaStemConditioner works without Demucs in bf16
        sys.path.insert(0, str(ROOT / "audiocraft"))
        from audiocraft.modules.conditioners import ChromaStemConditioner, WavCondition

        old_env = os.environ.get("AUDIOCRAFT_DISABLE_DEMUCS")
        os.environ["AUDIOCRAFT_DISABLE_DEMUCS"] = "1"
        try:
            cond = ChromaStemConditioner(
                output_dim=16, sample_rate=32000, n_chroma=12,
                radix2_exp=12, duration=2.0, match_len_on_eval=False, device="cpu",
            )
            self.assertIsNone(cond.demucs)
            cond.output_proj.to(dtype=torch.bfloat16)
            wav = torch.randn(1, 1, 32000)
            wc = WavCondition(wav, torch.tensor([32000]), sample_rate=[32000], path=[None])
            emb, mask = cond(cond.tokenize(wc))
            self.assertEqual(emb.dtype, torch.bfloat16)
            self.assertEqual(emb.shape[-1], 16)
            self.assertGreater(int(mask.sum()), 0)
        finally:
            if old_env is None:
                os.environ.pop("AUDIOCRAFT_DISABLE_DEMUCS", None)
            else:
                os.environ["AUDIOCRAFT_DISABLE_DEMUCS"] = old_env

        # 3. Dual-condition (description + self_wav) flows through counterfactual loss and VAConditioningProvider
        seen_keys = []

        class MelodyDummyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(7, 12)
                self.output = nn.Linear(12, 7)
                self.requires_grad_(False)

            def compute_predictions(self, tokens, attributes, conditions, return_hidden=False):
                seen_keys.append(set(conditions.keys()))
                text, text_mask = conditions["description"]
                mel, mel_mask = conditions["self_wav"]
                pooled = (text.sum(1) / text_mask.sum(1, keepdim=True).clamp_min(1)) + (
                    mel.sum(1) / mel_mask.sum(1, keepdim=True).clamp_min(1)
                )
                hidden = self.embedding(tokens[:, 0]) + pooled[:, None]
                logits = self.output(hidden)[:, None]
                mask = torch.ones_like(tokens, dtype=torch.bool)
                return SimpleNamespace(logits=logits, mask=mask)

        class MelodyCache:
            def __init__(self):
                self.items = {
                    "m1": {
                        "tokens": torch.tensor([[1, 2, 3, 4]]),
                        "neutral": torch.randn(3, 12),
                        "self_wav": torch.randn(5, 12),
                        "self_wav_mask": torch.tensor([True, True, True, False, False]),
                        "valid_steps": 4,
                        "valid_seconds": 4.0,
                    },
                }

            def get(self, row):
                return self.items[row["song_id"]]

        rows = [{"song_id": "m1", "valence_norm": 0.5, "arousal_norm": -0.4}]
        batch = prepare_batch(rows, MelodyCache(), torch.device("cpu"), torch.float32)
        self.assertIn("self_wav", batch)
        adapter = VATextAdapter(
            text_dim=12, hidden_dim=8, num_layers=1, num_heads=2,
            ffn_multiplier=2, max_positions=16, dropout=0.1,
            emotion_num_tokens=4, emotion_num_frequencies=8,
        )
        settings = {
            "lambda_cf": 0.5, "cf_margin": 0.05, "cf_min_delta": 0.5,
            "cf_mode": "decoupled", "cf_loss_type": "margin", "cf_beta": 10.0, "loss_chunk_size": 4,
        }
        vals = student_counterfactual_losses(SimpleNamespace(lm=MelodyDummyLM()), adapter, batch, settings)
        self.assertTrue(bool(torch.isfinite(vals["loss"])))
        self.assertTrue(all(keys == {"description", "self_wav"} for keys in seen_keys))


if __name__ == "__main__":
    unittest.main()
