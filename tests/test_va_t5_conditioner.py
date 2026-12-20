import ast
import __future__
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

HAS_T5 = (importlib.util.find_spec('torch') is not None
          and importlib.util.find_spec('transformers') is not None)
if HAS_T5:
    import torch
    from torch import nn
    from transformers import T5Config, T5EncoderModel


@unittest.skipUnless(HAS_T5, 'T5 numerical regression checks require PyTorch and Transformers')
class T5ConditionerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual vendored forward without importing optional
        # AudioCraft audio/GPU dependencies or downloading model weights.
        path = Path(__file__).resolve().parents[1] / 'audiocraft/audiocraft/modules/conditioners.py'
        source = ast.parse(path.read_text())
        conditioner = next(node for node in source.body
                           if isinstance(node, ast.ClassDef) and node.name == 'T5Conditioner')
        forward = next(node for node in conditioner.body
                       if isinstance(node, ast.FunctionDef) and node.name == 'forward')
        scope = {'torch': torch}
        code = compile(ast.Module(body=[forward], type_ignores=[]), str(path), 'exec',
                       flags=__future__.annotations.compiler_flag)
        exec(code, scope)
        cls.forward = staticmethod(scope['forward'])

    def setUp(self):
        torch.manual_seed(42)
        encoder = T5EncoderModel(T5Config(vocab_size=32, d_model=32, d_ff=64, d_kv=8,
                                         num_heads=4, num_layers=1, dropout_rate=0)).eval()
        self.conditioner = SimpleNamespace(
            t5=encoder, output_proj=nn.Linear(32, 24), finetune=False,
            autocast=torch.autocast('cpu', dtype=torch.bfloat16))
        self.inputs = {'input_ids': torch.ones(2, 8, dtype=torch.long),
                       'attention_mask': torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0],
                                                      [0, 0, 0, 0, 0, 0, 0, 0]])}

    def test_bfloat16_null_cfg_is_finite_zero_and_mask_is_not_mutated(self):
        original = self.inputs['attention_mask'].clone()
        with torch.no_grad():
            encoded, mask = self.forward(self.conditioner, self.inputs)
        self.assertTrue(bool(torch.isfinite(encoded).all()))
        self.assertEqual(float(encoded[1].abs().sum()), 0)
        self.assertEqual(float(encoded[0, 4:].abs().sum()), 0)
        self.assertIs(mask, self.inputs['attention_mask'])
        self.assertTrue(torch.equal(mask, original))

    def test_valid_text_embeddings_match_the_original_encoder_path(self):
        conditioner = self.conditioner
        with torch.no_grad(), conditioner.autocast:
            raw = conditioner.t5(**self.inputs).last_hidden_state
        with torch.no_grad():
            expected = conditioner.output_proj(raw.to(conditioner.output_proj.weight))
            actual, mask = self.forward(conditioner, self.inputs)
        torch.testing.assert_close(actual[mask.bool()], expected[mask.bool()], rtol=0, atol=0)

    def test_nonfinite_valid_tokens_are_not_silently_replaced(self):
        class InvalidEncoder(nn.Module):
            def forward(self, **inputs):
                output = torch.zeros(2, 8, 32)
                output[0, 0] = float('nan')
                return SimpleNamespace(last_hidden_state=output)

        self.conditioner.t5 = InvalidEncoder()
        with torch.no_grad():
            encoded, mask = self.forward(self.conditioner, self.inputs)
        self.assertTrue(bool(torch.isnan(encoded[0, 0]).all()))
        self.assertEqual(float(encoded[1].abs().sum()), 0)


if __name__ == '__main__':
    unittest.main()
