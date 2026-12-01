"""DINOv2 appearance encoder: export-friendly position-embedding resize equals
the stock HF model; mask pooling semantics."""

import os
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from hqsmem.appearance import DinoV2AppearanceEncoder
from hqsmem.interp import bicubic_matrix, bicubic_resize
from tests.clip import load_clip, weights_dir

DINO_DIR = os.path.join(weights_dir(), "dino", "dinov2-small")


class BicubicMatrixTest(unittest.TestCase):
    def test_matches_torch_bicubic(self):
        torch.manual_seed(0)
        for in_h, in_w, out_h, out_w in ((37, 37, 21, 37), (37, 37, 37, 37), (37, 37, 50, 29),
                                         (5, 4, 3, 9)):
            x = torch.randn(1, 6, in_h, in_w, dtype=torch.float64)
            expected = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False)
            rows = torch.tensor(bicubic_matrix(in_h, out_h))
            cols = torch.tensor(bicubic_matrix(in_w, out_w))
            actual = torch.einsum("yi,ncij,xj->ncyx", rows, x, cols)
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(bicubic_resize(x, (out_h, out_w)), expected,
                                       rtol=1e-10, atol=1e-10)


class DinoEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(os.path.join(DINO_DIR, "model.safetensors")):
            raise unittest.SkipTest("DINOv2 weights not available")
        cls.encoder = DinoV2AppearanceEncoder(DINO_DIR, "cpu")
        frames, cls.labels = load_clip(num_frames=1)
        cls.frame = frames[0]

    def test_matches_stock_transformers_model(self):
        from transformers import AutoModel

        stock = AutoModel.from_pretrained(DINO_DIR, local_files_only=True,
                                          attn_implementation="eager").eval()
        self.assertNotEqual(type(stock.embeddings), type(self.encoder.model.embeddings))
        with torch.inference_mode():
            pixels = self.encoder.preprocess(self.frame)
            self.assertEqual(tuple(pixels.shape), (1, 3, 294, 518))
            expected = stock(pixel_values=pixels).last_hidden_state[:, 1:]
            actual = self.encoder.net(pixels)
            square = torch.randn(1, 3, 518, 518)
            torch.testing.assert_close(self.encoder.net(square),
                                       stock(pixel_values=square).last_hidden_state[:, 1:])
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_pooling(self):
        self.encoder.encode(self.frame)
        self.assertEqual(self.encoder.grid_size, (21, 37))
        masks = [self.labels == 1, np.zeros_like(self.labels, dtype=bool), self.labels >= 0]
        descriptors = self.encoder.pool_many(masks)
        self.assertIsNone(descriptors[1])
        for descriptor in (descriptors[0], descriptors[2]):
            self.assertEqual(descriptor.shape, (384,))
            self.assertAlmostEqual(float(np.linalg.norm(descriptor)), 1.0, places=5)
        # whole-frame descriptor == normalised mean of all patch tokens
        mean = self.encoder.feature_map.flatten(1).mean(dim=1)
        np.testing.assert_allclose(descriptors[2], (mean / mean.norm()).numpy(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
