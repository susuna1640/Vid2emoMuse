import importlib.util
from types import SimpleNamespace
import unittest


HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import torch.nn.functional as F
    from torch import nn

    from emusic.adapter import VATextAdapter
    from emusic.bridge import MERTBridge, mert_alignment_loss, pool_musicgen_windows
    from emusic.engine import bridge_losses, student_direct_mert_losses, student_mert_losses
    from emusic.losses import audio_token_cross_entropy
    from emusic.mert import MERTNormalizer, _window_pool, window_index_range


@unittest.skipUnless(HAS_TORCH, "MERT bridge numerical tests require PyTorch")
class MERTBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_window_pool_tracks_partial_audio_and_padding(self):
        features = torch.arange(20, dtype=torch.float32).view(5, 4)
        pooled, mask = _window_pool(features, valid_seconds=6.0, duration=15.0, window_seconds=5.0)
        self.assertEqual(tuple(pooled.shape), (3, 4))
        self.assertTrue(torch.equal(mask, torch.tensor([True, True, False])))
        torch.testing.assert_close(pooled[0], features[:5].mean(0))
        torch.testing.assert_close(pooled[1], features[4:].mean(0))
        self.assertEqual(float(pooled[2].abs().sum()), 0.0)

    def test_musicgen_pool_uses_the_same_physical_window_ranges_as_mert(self):
        features = torch.arange(5, dtype=torch.float32).view(5, 1)
        expected, expected_mask = _window_pool(
            features, valid_seconds=6.0, duration=15.0, window_seconds=5.0,
        )
        actual, actual_mask = pool_musicgen_windows(
            features[None], torch.ones(1, 5, dtype=torch.bool),
            torch.tensor([5]), torch.tensor([6.0]), num_windows=3, window_seconds=5.0,
        )
        torch.testing.assert_close(actual[0], expected)
        self.assertTrue(torch.equal(actual_mask[0], expected_mask))
        self.assertEqual(window_index_range(5, 6.0, 0.0, 5.0), (0, 5))
        self.assertEqual(window_index_range(5, 6.0, 5.0, 6.0), (4, 5))

    def test_masked_mert_loss_ignores_invalid_nan_windows(self):
        prediction = torch.randn(2, 3, 4, requires_grad=True)
        target = torch.randn(2, 3, 4)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        target = target.masked_fill(~mask.unsqueeze(-1), float("nan"))
        values = mert_alignment_loss(prediction, target, mask)
        expected = F.smooth_l1_loss(prediction[mask], target[mask])
        torch.testing.assert_close(values["smooth_l1"], expected)
        values["loss"].backward()
        self.assertTrue(bool(torch.isfinite(prediction.grad).all()))
        self.assertEqual(values["windows"], 3)

    def test_bridge_shape_masking_and_gradients(self):
        bridge = MERTBridge(6, 4, num_windows=3, window_seconds=5.0, hidden_dim=8,
                            num_heads=2, num_layers=2, ffn_multiplier=2, dropout=0.0)
        hidden = torch.randn(2, 2, 5, 6, requires_grad=True)
        mask = torch.tensor([[[1, 1, 1, 0, 0], [1, 1, 1, 0, 0]],
                             [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]]], dtype=torch.bool)
        predicted, window_mask = bridge(
            hidden, mask, torch.tensor([3, 5]), torch.tensor([6.0, 15.0]), return_mask=True,
        )
        self.assertEqual(tuple(predicted.shape), (2, 3, 4))
        self.assertEqual(len(bridge.blocks), 2)
        self.assertEqual(float(predicted[0, 2].abs().sum()), 0.0)
        self.assertTrue(torch.equal(window_mask, torch.tensor([[True, True, False],
                                                                [True, True, True]])))
        values = mert_alignment_loss(predicted, torch.randn_like(predicted),
                                     torch.tensor([[True, True, False], [True, True, True]]))
        values["loss"].backward()
        self.assertGreater(float(hidden.grad.abs().sum()), 0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in bridge.parameters() if p.grad is not None), 0)

    def test_bridge_keeps_fully_padded_windows_zero(self):
        bridge = MERTBridge(6, 4, num_windows=2, window_seconds=5.0, hidden_dim=8,
                            num_heads=2, num_layers=2, ffn_multiplier=2, dropout=0.0)
        hidden = torch.full((1, 2, 3, 6), float("nan"))
        prediction = bridge(hidden, torch.zeros(1, 2, 3, dtype=torch.bool),
                            torch.tensor([3]), torch.tensor([15.0]))
        self.assertTrue(bool(torch.isfinite(prediction).all()))
        self.assertEqual(float(prediction.abs().sum()), 0.0)

    def test_token_ce_matches_dense_masked_cross_entropy(self):
        logits = torch.randn(2, 2, 3, 7, requires_grad=True)
        targets = torch.randint(7, (2, 2, 3))
        mask = torch.tensor([[[1, 1, 0], [1, 0, 0]], [[1, 1, 1], [1, 1, 0]]], dtype=torch.bool)
        values = audio_token_cross_entropy(logits, targets, mask, chunk_size=2)
        torch.testing.assert_close(values["ce"], F.cross_entropy(logits[mask], targets[mask]))
        values["ce"].backward()
        self.assertEqual(float(logits.grad[~mask].abs().sum()), 0.0)

    def test_bridge_and_adapter_training_boundaries(self):
        class FrozenLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(9, 6)
                self.output = nn.Linear(6, 9)
                self.requires_grad_(False)

            def compute_predictions(self, tokens, attributes, conditions, return_hidden=False):
                if attributes != []:
                    raise AssertionError("No raw attributes expected")
                text, text_mask = conditions["description"]
                pooled = text.sum(1) / text_mask.sum(1, keepdim=True).clamp_min(1)
                hidden = self.embedding(tokens).add(pooled[:, None, None])
                logits = self.output(hidden)
                mask = torch.ones_like(tokens, dtype=torch.bool)
                return SimpleNamespace(logits=logits, mask=mask, hidden=hidden if return_hidden else None)

        model = SimpleNamespace(lm=FrozenLM())
        adapter = VATextAdapter(6, hidden_dim=8, num_layers=1, num_heads=2,
                                ffn_multiplier=2, max_positions=4)
        bridge = MERTBridge(6, 4, num_windows=2, window_seconds=2.0, hidden_dim=8,
                            num_heads=2, num_layers=2, ffn_multiplier=2, dropout=0.0)
        normalizer = MERTNormalizer(torch.zeros(4), torch.ones(4))
        tokens = torch.randint(9, (2, 2, 3))
        neutral = (torch.randn(2, 3, 6), torch.ones(2, 3, dtype=torch.bool))
        emotional = (torch.randn(2, 3, 6), torch.ones(2, 3, dtype=torch.bool))
        valid_mask = torch.ones_like(tokens, dtype=torch.bool)
        valid_mask[0, :, 1:] = False
        batch = {
            "tokens": tokens, "valid_mask": valid_mask,
            "neutral": neutral, "emotional": emotional,
            "va": torch.tensor([[0.2, -0.3], [-0.1, 0.4]]),
            "valid_steps": torch.tensor([1, 3]), "valid_seconds": torch.tensor([1.0, 3.0]),
            "mert": torch.randn(2, 2, 4), "mert_mask": torch.ones(2, 2, dtype=torch.bool),
        }
        loss_settings = {"loss_chunk_size": 4, "lambda_mert": 0.5,
                         "smooth_l1_weight": 1.0, "cosine_weight": 1.0}

        calibrated = bridge_losses(model, bridge, normalizer, batch, loss_settings)
        self.assertEqual(calibrated["windows"], 3)
        calibrated["loss"].backward()
        self.assertTrue(all(p.grad is None for p in model.lm.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in bridge.parameters() if p.grad is not None), 0)
        bridge.zero_grad(set_to_none=True)
        bridge.requires_grad_(False)

        student_batch = {key: value for key, value in batch.items()
                         if key not in {"mert", "mert_mask"}}
        values = student_mert_losses(model, adapter, bridge, student_batch, loss_settings)
        self.assertEqual(values["windows"], 3)
        self.assertIn("mert_teacher", values)
        values["loss"].backward()
        self.assertTrue(all(p.grad is None for p in model.lm.parameters()))
        self.assertTrue(all(p.grad is None for p in bridge.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in adapter.parameters() if p.grad is not None), 0)

        adapter.zero_grad(set_to_none=True)
        student_batch["emotional"] = student_batch["neutral"]
        matching = student_mert_losses(model, adapter, bridge, student_batch, loss_settings)
        torch.testing.assert_close(matching["mert_teacher"], torch.zeros_like(matching["mert_teacher"]),
                                   atol=1e-6, rtol=0)

    def test_direct_gt_mert_trains_adapter_and_bridge_without_teacher(self):
        class FrozenLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(9, 6)
                self.output = nn.Linear(6, 9)
                self.requires_grad_(False)

            def compute_predictions(self, tokens, attributes, conditions, return_hidden=False):
                text, text_mask = conditions["description"]
                pooled = text.sum(1) / text_mask.sum(1, keepdim=True).clamp_min(1)
                hidden = self.embedding(tokens).add(pooled[:, None, None])
                return SimpleNamespace(logits=self.output(hidden), mask=torch.ones_like(tokens, dtype=torch.bool),
                                       hidden=hidden if return_hidden else None)

        model = SimpleNamespace(lm=FrozenLM())
        adapter = VATextAdapter(6, hidden_dim=8, num_layers=1, num_heads=2,
                                ffn_multiplier=2, max_positions=4)
        bridge = MERTBridge(6, 4, num_windows=2, window_seconds=2.0, hidden_dim=8,
                            num_heads=2, num_layers=2, ffn_multiplier=2, dropout=0.0)
        batch = {
            "tokens": torch.randint(9, (2, 2, 3)),
            "valid_mask": torch.ones(2, 2, 3, dtype=torch.bool),
            "neutral": (torch.randn(2, 3, 6), torch.ones(2, 3, dtype=torch.bool)),
            "va": torch.tensor([[0.2, -0.3], [-0.1, 0.4]]),
            "valid_steps": torch.tensor([3, 3]), "valid_seconds": torch.tensor([3.0, 3.0]),
            "mert": torch.randn(2, 2, 4), "mert_mask": torch.ones(2, 2, dtype=torch.bool),
        }
        settings = {"loss_chunk_size": 4, "lambda_mert": 0.5,
                    "smooth_l1_weight": 1.0, "cosine_weight": 1.0}
        normalizer = MERTNormalizer(torch.zeros(4), torch.ones(4))
        values = student_direct_mert_losses(model, adapter, bridge, normalizer, batch, settings)
        self.assertIn("mert_gt", values)
        self.assertEqual(values["windows"], 4)
        values["loss"].backward()
        self.assertTrue(all(p.grad is None for p in model.lm.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in adapter.parameters() if p.grad is not None), 0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in bridge.parameters() if p.grad is not None), 0)


if __name__ == "__main__":
    unittest.main()
