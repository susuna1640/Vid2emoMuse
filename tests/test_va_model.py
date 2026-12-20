import importlib.util
from types import SimpleNamespace
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from emusic.adapter import VATextAdapter, VAConditioningProvider, parse_va
    from emusic.losses import distillation_losses


@unittest.skipUnless(HAS_TORCH, "Run numerical/gradient checks in the genmusic environment")
class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @staticmethod
    def make_adapter(text_dim):
        return VATextAdapter(text_dim, hidden_dim=8, num_layers=2, num_heads=2,
                             ffn_multiplier=2, max_positions=8)

    def test_zero_initialization_padding_and_neutral_vs_missing_va(self):
        adapter = self.make_adapter(12)
        text = torch.randn(3, 5, 12)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
        text = text * mask.unsqueeze(-1)
        va = torch.tensor([[0.2, -0.4], [0.0, 0.0], [0.0, 0.0]])
        self.assertTrue(torch.equal(adapter(text, va, mask), text))
        self.assertTrue(torch.equal(adapter(text, va, mask.long()), text))
        with torch.no_grad():
            adapter.output_projection.weight.normal_()
            adapter.output_projection.bias.fill_(0.5)
        actual = adapter(text, va, mask, torch.tensor([True, False, False]))
        self.assertTrue(torch.equal(actual[1], text[1]))
        self.assertEqual(float(actual[0, 3:].detach().abs().sum()), 0.0)
        self.assertEqual(float(actual[2].detach().abs().sum()), 0.0)
        self.assertEqual(parse_va(None), ((0.0, 0.0), False))
        self.assertEqual(parse_va("0,0"), ((0.0, 0.0), True))

    def test_cfg_provider_preserves_null_branch_after_training(self):
        class BaseProvider(nn.Module):
            def tokenize(self, attributes):
                return torch.tensor([item.text["description"] is not None for item in attributes])

            def forward(self, active):
                mask = active[:, None].expand(-1, 2)
                text = torch.ones(len(active), 2, 6) * mask.unsqueeze(-1)
                return {"description": (text, mask)}

        adapter = self.make_adapter(6)
        with torch.no_grad():
            adapter.output_projection.weight.normal_()
            adapter.output_projection.bias.fill_(1)
        provider = VAConditioningProvider(BaseProvider(), adapter)
        attrs = [SimpleNamespace(text={"description": "piano", "va": "0,0"}),
                 SimpleNamespace(text={"description": None, "va": None}),
                 SimpleNamespace(text={"description": "piano"})]
        text, mask = provider(provider.tokenize(attrs))["description"]
        self.assertEqual(float(text[1].detach().abs().sum()), 0.0)
        self.assertTrue(torch.equal(text[2], torch.ones(2, 6)))
        self.assertFalse(torch.equal(text[0], text[2]))

    def test_loss_ignores_invalid_nan_positions_and_matches_dense_kl(self):
        student = torch.randn(2, 2, 3, 7, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        targets = torch.randint(7, (2, 2, 3))
        mask = torch.ones_like(targets, dtype=torch.bool)
        mask[:, 1, -1] = False
        s = student.masked_fill(~mask.unsqueeze(-1), float("nan"))
        t = teacher.masked_fill(~mask.unsqueeze(-1), float("nan"))
        result = distillation_losses(s, t, targets, mask, temperature=2, chunk_size=3)
        expected_ce = F.cross_entropy(student[mask], targets[mask])
        expected_kl = F.kl_div(F.log_softmax(student[mask] / 2, -1),
                               F.log_softmax(teacher[mask].detach() / 2, -1),
                               log_target=True, reduction="batchmean") * 4
        torch.testing.assert_close(result["ce"], expected_ce)
        torch.testing.assert_close(result["kl"], expected_kl)
        (result["ce"] + result["kl"]).backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(bool(torch.isfinite(student.grad).all()))
        self.assertEqual(float(student.grad[~mask].abs().sum()), 0.0)
        same = distillation_losses(student.detach(), student.detach(), targets, mask)
        self.assertAlmostEqual(float(same["kl"]), 0.0, places=6)

    def test_gradients_reach_both_va_encoders_through_frozen_backbone(self):
        adapter = self.make_adapter(12)
        backbone = nn.Linear(12, 7).requires_grad_(False)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01)
        text = torch.randn(2, 4, 12)
        mask = torch.ones(2, 4, dtype=torch.bool)
        va = torch.tensor([[0.2, -0.4], [-0.5, 0.6]])
        teacher = backbone(text + 0.4).detach()[:, None]
        targets = torch.randint(7, (2, 1, 4))
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            student = backbone(adapter(text, va, mask))[:, None]
            result = distillation_losses(student, teacher, targets, mask[:, None])
            (result["ce"] + result["kl"]).backward()
            if sum(float(p.grad.abs().sum()) for p in adapter.valence_encoder.parameters() if p.grad is not None) > 0:
                break
            optimizer.step()
        for module in (adapter.valence_encoder, adapter.arousal_encoder, adapter.blocks,
                       adapter.output_projection):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0)
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))

    def test_engine_uses_shared_audio_history_and_supports_diagnostic_modes(self):
        from emusic.engine import evaluate, predictions, student_ce_losses, student_losses
        from emusic.features import prepare_batch

        class FrozenLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(7, 12)
                self.output = nn.Linear(12, 7)
                self.requires_grad_(False)

            def compute_predictions(self, tokens, attributes, conditions, return_hidden=False):
                assert attributes == []
                text, text_mask = conditions["description"]
                pooled = text.sum(1) / text_mask.sum(1, keepdim=True)
                hidden = self.embedding(tokens[:, 0]) + pooled[:, None]
                logits = self.output(hidden)[:, None]
                mask = torch.ones_like(tokens, dtype=torch.bool)
                mask[:, :, -1] = False
                return SimpleNamespace(logits=logits.masked_fill(~mask.unsqueeze(-1), float("nan")), mask=mask)

        class Cache:
            def __init__(self):
                self.features = {
                    "1": dict(tokens=torch.tensor([[1, 2, 3]]), neutral=torch.randn(2, 12),
                              emotional=torch.randn(4, 12), valid_steps=3, valid_seconds=3.0),
                    "2": dict(tokens=torch.tensor([[3, 2, 1]]), neutral=torch.randn(3, 12),
                              emotional=torch.randn(2, 12), valid_steps=2, valid_seconds=2.0),
                }

            def get(self, row):
                return self.features[row["song_id"]]

        rows = [{"song_id": "1", "valence_norm": -0.4, "arousal_norm": 0.3},
                {"song_id": "2", "valence_norm": 0.6, "arousal_norm": -0.2}]
        cache = Cache()
        model = SimpleNamespace(lm=FrozenLM())
        adapter = self.make_adapter(12)
        device = torch.device("cpu")
        batch = prepare_batch(rows, cache, device, torch.float32)
        settings = dict(temperature=1.0, loss_chunk_size=2, lambda_kd=1.0)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01)
        before = {key: value.clone() for key, value in model.lm.state_dict().items()}
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                teacher = predictions(model, batch["tokens"], batch["emotional"])
            values = student_losses(model, adapter, batch, teacher, settings)
            values["loss"].backward()
            optimizer.step()
        for key, value in model.lm.state_dict().items():
            self.assertTrue(torch.equal(before[key], value))
        report = evaluate(model, adapter, [rows], cache, device, torch.float32,
                          {"training": settings, "seed": 42}, all_rows=rows)
        self.assertEqual(set(report), {"student", "neutral", "shuffled_va"})
        self.assertTrue(all(metrics["tokens"] == 4 for metrics in report.values()))
        self.assertTrue(all(metrics["loss"] > 0 for metrics in report.values()))

        class TeacherForbiddenLM(FrozenLM):
            def compute_predictions(self, tokens, attributes, conditions, return_hidden=False):
                text, _ = conditions["description"]
                if text.shape[1] == 4:  # Emotional caption's padded length in this fixture.
                    raise AssertionError("CE-only must not invoke the emotional-text teacher")
                return super().compute_predictions(tokens, attributes, conditions, return_hidden=return_hidden)

        ce_only_settings = dict(temperature=1.0, loss_chunk_size=2, lambda_kd=0.0)
        ce_model = SimpleNamespace(lm=TeacherForbiddenLM())
        ce_batch = prepare_batch(rows, cache, device, torch.float32)
        ce_values = student_ce_losses(ce_model, adapter, ce_batch, ce_only_settings)
        self.assertEqual(float(ce_values["kl"]), 0.0)
        torch.testing.assert_close(ce_values["loss"], ce_values["ce"])
        ce_report = evaluate(ce_model, adapter, [rows], cache, device, torch.float32,
                             {"training": ce_only_settings, "seed": 42}, all_rows=rows)
        self.assertEqual(set(ce_report), {"student", "neutral", "shuffled_va"})

    def test_bfloat16_conditions_and_checkpoint_roundtrip(self):
        import tempfile
        from pathlib import Path
        from emusic.runtime import atomic_torch_save

        adapter = self.make_adapter(12)
        text = torch.randn(2, 3, 12).bfloat16()
        mask = torch.ones(2, 3, dtype=torch.bool)
        va = torch.tensor([[0.1, 0.2], [-0.3, 0.4]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertTrue(torch.equal(adapter(text, va, mask), text))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            atomic_torch_save({"settings": adapter.settings, "adapter": adapter.state_dict()}, path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            restored = VATextAdapter(**checkpoint["settings"])
            restored.load_state_dict(checkpoint["adapter"])
            self.assertTrue(torch.equal(restored(text, va, mask), text))


    def test_parallel_va_decoupling_and_scalar_mlp_tokens(self):
        from emusic.adapter import EmotionScalarMLP

        torch.manual_seed(0)
        mlp = EmotionScalarMLP(hidden_dim=8, num_tokens=4, num_frequencies=8, dropout=0.1).eval()
        scalars = torch.tensor([[-0.7], [0.0], [0.7]])
        tokens = mlp(scalars)
        self.assertEqual(tuple(tokens.shape), (3, 4, 8))
        self.assertFalse(torch.allclose(tokens[0], tokens[1]))
        self.assertFalse(torch.allclose(tokens[1], tokens[2]))

        adapter = VATextAdapter(
            text_dim=12, hidden_dim=8, num_layers=2, num_heads=2,
            ffn_multiplier=2, max_positions=16, dropout=0.1,
            emotion_num_tokens=4, emotion_num_frequencies=8,
        ).eval()
        with torch.no_grad():
            nn.init.normal_(adapter.output_projection.weight, std=0.1)

        text = torch.randn(1, 5, 12)
        mask = torch.tensor([[True, True, True, True, False]])
        va_base = torch.tensor([[0.2, -0.3]])
        va_diff_v = torch.tensor([[-0.8, -0.3]])
        va_diff_a = torch.tensor([[0.2, 0.9]])

        # Zeroing valence_scale isolates arousal completely.
        out_v0_base = adapter(text, va_base, mask, valence_scale=0.0, arousal_scale=1.0)
        out_v0_diff_v = adapter(text, va_diff_v, mask, valence_scale=0.0, arousal_scale=1.0)
        out_v0_diff_a = adapter(text, va_diff_a, mask, valence_scale=0.0, arousal_scale=1.0)
        torch.testing.assert_close(out_v0_base, out_v0_diff_v)
        self.assertFalse(torch.allclose(out_v0_base, out_v0_diff_a))

        # Zeroing arousal_scale isolates valence completely.
        out_a0_base = adapter(text, va_base, mask, valence_scale=1.0, arousal_scale=0.0)
        out_a0_diff_a = adapter(text, va_diff_a, mask, valence_scale=1.0, arousal_scale=0.0)
        out_a0_diff_v = adapter(text, va_diff_v, mask, valence_scale=1.0, arousal_scale=0.0)
        torch.testing.assert_close(out_a0_base, out_a0_diff_a)
        self.assertFalse(torch.allclose(out_a0_base, out_a0_diff_v))

        # Padding positions remain zero.
        self.assertEqual(float(out_v0_base[:, -1].abs().sum()), 0.0)
        self.assertEqual(float(out_a0_base[:, -1].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
