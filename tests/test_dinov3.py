"""DINOv3 ViT path of the appearance encoder, on a tiny randomly initialised model
(the real weights are gated; this checks token slicing, grid logic, pooling and tracing)."""
import os
import tempfile
import unittest

import numpy as np
import torch

from hqsmem.appearance import DinoAppearanceEncoder


def _tiny_dinov3(path, registers=4):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    cfg = DINOv3ViTConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, patch_size=16, num_register_tokens=registers)
    torch.manual_seed(0)
    DINOv3ViTModel(cfg).eval().save_pretrained(path)


class DinoV3EncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        _tiny_dinov3(cls.tmp)

    def test_grid_tokens_and_pooling(self):
        enc = DinoAppearanceEncoder(self.tmp, "cpu", longest_edge=512, patch_size=16, dimensions=64)
        self.assertEqual(enc.model_type, "dinov3_vit")
        self.assertEqual(enc.num_register_tokens, 4)
        frame = (np.random.default_rng(0).random((720, 1280, 3)) * 255).astype(np.uint8)
        fmap = enc.encode(frame)
        self.assertEqual(tuple(fmap.shape), (64, 18, 32))  # 512x288 / 16
        # Patch tokens = everything after CLS + 4 registers.
        with torch.no_grad():
            full = enc.model(pixel_values=enc.preprocess(frame)).last_hidden_state
        self.assertEqual(full.shape[1], 1 + 4 + 18 * 32)
        torch.testing.assert_close(fmap.permute(1, 2, 0).reshape(-1, 64), full[0, 5:])
        mask = np.zeros((720, 1280), bool)
        mask[100:400, 200:700] = True
        d = enc.pool(mask)
        self.assertEqual(d.shape, (64,))
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0, places=5)
        self.assertIsNone(enc.pool(np.zeros((720, 1280), bool)))
        self.assertEqual(list(enc.modules()), ["dino:dinov3_vit"])

    def test_traces(self):
        enc = DinoAppearanceEncoder(self.tmp, "cpu", longest_edge=512, patch_size=16)
        x = torch.randn(1, 3, 288, 512)
        with torch.no_grad():
            ref = enc.net(x)
            traced = torch.jit.trace(enc.net, (x,), check_trace=False)
            torch.testing.assert_close(traced(x), ref)

    def test_patch_size_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            DinoAppearanceEncoder(self.tmp, "cpu", longest_edge=518, patch_size=14)


if __name__ == "__main__":
    unittest.main()
