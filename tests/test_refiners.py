"""Refiner adapters: proposal counts, equivalence to the reference packages,
batched == per-box decoding. CPU, one 640-wide demo frame."""

import os
import unittest

import numpy as np
import torch

from hqsmem.refiners import build_refiner
from hqsmem.selection import tight_bounding_box
from tests.clip import load_clip, weights_dir


def _have(path):
    return os.path.isfile(os.path.join(weights_dir(), path))


class _RefinerCase:
    segmenter = None
    checkpoint = None

    @classmethod
    def setUpClass(cls):
        if not _have(cls.checkpoint):
            raise unittest.SkipTest(f"{cls.checkpoint} not available")
        torch.set_grad_enabled(False)
        frames, labels = load_clip(num_frames=1)
        cls.image = frames[0]
        cls.boxes = [tight_bounding_box(labels == i) for i in (1, 2, 3)]
        cls.refiners = {p: build_refiner(cls.segmenter, weights_dir(), "cpu", p) for p in (1, 3)}
        for refiner in cls.refiners.values():
            refiner.set_image(cls.image)

    def test_proposal_counts_and_shapes(self):
        for p, refiner in self.refiners.items():
            single = refiner.predict_candidates(self.boxes[0])
            self.assertEqual(len(single), p)
            batch = refiner.predict_candidates_batch(self.boxes)
            self.assertEqual(len(batch), len(self.boxes))
            for masks in batch:
                self.assertEqual(len(masks), p)
                for mask in masks:
                    self.assertEqual(mask.dtype, np.bool_)
                    self.assertEqual(mask.shape, self.image.shape[:2])
                    self.assertTrue(mask.any())

    def test_batched_matches_per_box(self):
        refiner = self.refiners[3]
        logits_batch, iou_batch = refiner.decode_logits(self.boxes)
        for k, box in enumerate(self.boxes):
            logits, iou = refiner.decode_logits([box])
            torch.testing.assert_close(logits_batch[k:k + 1], logits, rtol=1e-4, atol=1e-3)
            torch.testing.assert_close(iou_batch[k:k + 1], iou, rtol=1e-4, atol=1e-4)

    def test_single_proposal_is_top1_of_three(self):
        logits3, iou3 = self.refiners[3].decode_logits(self.boxes)
        logits1, iou1 = self.refiners[1].decode_logits(self.boxes)
        torch.testing.assert_close(iou1, iou3)
        best = torch.argmax(iou3, dim=1)
        expected = logits3[torch.arange(len(self.boxes)), best][:, None]
        torch.testing.assert_close(logits1, expected, rtol=1e-5, atol=1e-4)


class LightHQSamTests(_RefinerCase, unittest.TestCase):
    segmenter = "light_hq_sam"
    checkpoint = "refiners/sam_hq_vit_tiny.pth"

    def test_single_proposal_equals_sam_predictor(self):
        """num_proposals=1 is exactly SamPredictor.predict(multimask_output=True)."""
        from segment_anything_hq import SamPredictor

        refiner = self.refiners[1]
        predictor = SamPredictor(refiner.model)
        predictor.set_image(self.image, image_format="RGB")
        torch.testing.assert_close(predictor.features, refiner.features[0])
        ours = refiner.predict_candidates_batch(self.boxes)
        for box, masks in zip(self.boxes, ours):
            reference, _, low_res = predictor.predict(
                box=np.asarray(box, dtype=np.float32), multimask_output=True)
            self.assertEqual(reference.shape[0], 1)
            logits, _ = refiner.decode_logits([box])
            torch.testing.assert_close(logits, torch.as_tensor(low_res)[None],
                                       rtol=1e-4, atol=1e-3)
            disagreement = np.logical_xor(reference[0], masks[0]).mean()
            self.assertLess(disagreement, 1e-4)

    def test_three_proposals_are_sam_multimask_plus_hq(self):
        refiner = self.refiners[3]
        model = refiner.model
        image_embeddings, _ = refiner.features
        boxes = torch.as_tensor(refiner.transform.apply_boxes(
            np.asarray(self.boxes, dtype=np.float32), refiner.image_shape))
        sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
        _, interm = model.image_encoder(refiner.preprocess(self.image)[0])
        reference_kwargs = dict(
            image_embeddings=image_embeddings,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            interm_embeddings=interm,
        )
        hq_only, _ = model.mask_decoder(multimask_output=True, hq_token_only=True,
                                        **reference_kwargs)
        merged_best, _ = model.mask_decoder(multimask_output=True, hq_token_only=False,
                                            **reference_kwargs)
        logits, iou = refiner.decode_logits(self.boxes)
        sam_multi = logits - hq_only  # (K, 3, 256, 256): each SAM multimask logit
        best = torch.argmax(iou, dim=1)
        torch.testing.assert_close(sam_multi[torch.arange(len(self.boxes)), best][:, None] + hq_only,
                                   merged_best, rtol=1e-4, atol=1e-3)


class EfficientViTSamTests(_RefinerCase, unittest.TestCase):
    segmenter = "efficientvit_sam_l0"
    checkpoint = "refiners/efficientvit_sam_l0.pt"

    def test_matmul_bicubic_neck_matches_vendored_model(self):
        """The export-friendly neck upsampling equals the vendored model."""
        from efficientvit_sam import create_efficientvit_sam_model
        from hqsmem.refiners import _load_checkpoint

        stock = create_efficientvit_sam_model("efficientvit-sam-l0")
        stock.load_state_dict(_load_checkpoint(os.path.join(weights_dir(), self.checkpoint)))
        stock.eval()
        refiner = self.refiners[3]
        self.assertNotEqual(type(stock.image_encoder.neck.input_ops[0].op_list[1]),
                            type(refiner.model.image_encoder.neck.input_ops[0].op_list[1]))
        x, _ = refiner.preprocess(self.image)
        with torch.inference_mode():
            torch.testing.assert_close(refiner.encoder_net(x), stock.image_encoder(x),
                                       rtol=1e-4, atol=1e-4)

    def test_matches_vendored_predictor(self):
        """Proposals equal the vendored upstream predictor's multimask output."""
        from efficientvit_sam import EfficientViTSamPredictor

        refiner = self.refiners[3]
        predictor = EfficientViTSamPredictor(refiner.model)
        predictor.set_image(self.image, image_format="RGB")
        torch.testing.assert_close(predictor.features, refiner.features[0])
        ours = refiner.predict_candidates_batch(self.boxes)
        for box, masks in zip(self.boxes, ours):
            reference, scores, _ = predictor.predict(
                box=np.asarray(box, dtype=np.float32), multimask_output=True)
            self.assertEqual(reference.shape[0], 3)
            for p in range(3):
                disagreement = np.logical_xor(reference[p], masks[p]).mean()
                self.assertLess(disagreement, 1e-4)


if __name__ == "__main__":
    unittest.main()
