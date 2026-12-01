"""Evaluator API contract on a tiny demo clip (CPU).

For deaott__light_hq_sam and deaott__efficientvit_sam_l0: output shape /
dtype / value range, JSON diagnostics, model inventory, determinism across
two freshly built pipelines, and start() resetting all per-sequence state
(sequence A, then B, then A again gives identical A outputs).
"""

import contextlib
import io
import json
import os
import unittest

import numpy as np
import torch

from hqsmem.api import build_pipeline
from tests.clip import REPO_ROOT, load_clip, weights_dir

CONFIG_DIR = os.path.join(REPO_ROOT, "configs")
FRAMES_A = 6          # sequence A: 1001_3iEIq5HBY1s, 3 objects, 640 wide
FRAMES_B = 4          # sequence B: 1007_YCTBBdbKSSg, 2 objects, 480 wide


def run_sequence(pipeline, frames, labels):
    pipeline.start(frames[0], labels)
    return [pipeline.step(frame) for frame in frames[1:]]


def _required_weights(config):
    tracker = {"deaott": "DeAOTT", "deaots": "DeAOTS", "deaotl": "DeAOTL"}[config["model"]["tracker"]]
    refiner = {"light_hq_sam": "sam_hq_vit_tiny.pth",
               "efficientvit_sam_l0": "efficientvit_sam_l0.pt"}[config["model"]["segmenter"]]
    return [f"trackers/{tracker}_PRE_YTB_DAV.pth", f"refiners/{refiner}",
            "dino/dinov2-small/model.safetensors"]


class _ApiContract:
    config_name = None

    @classmethod
    def setUpClass(cls):
        cls.config_path = os.path.join(CONFIG_DIR, cls.config_name + ".json")
        with open(cls.config_path) as f:
            cls.config = json.load(f)
        missing = [p for p in _required_weights(cls.config)
                   if not os.path.isfile(os.path.join(weights_dir(), p))]
        if missing:
            raise unittest.SkipTest(f"weights not available: {missing}")
        cls.clip_a = load_clip(num_frames=FRAMES_A)
        cls.clip_b = load_clip(num_frames=FRAMES_B, width=480, sequence="1007_YCTBBdbKSSg",
                               keep_ids=(3, 6))
        # The evaluator prints its result JSON on stdout: building and running
        # the pipeline must not write to stdout.
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            cls.pipeline = build_pipeline(cls.config_path, weights_dir(), "cpu")
            cls.out_a1 = run_sequence(cls.pipeline, *cls.clip_a)
            cls.diag_a1 = cls.pipeline.diagnostics()
            cls.out_b = run_sequence(cls.pipeline, *cls.clip_b)
            cls.diag_b = cls.pipeline.diagnostics()
            cls.out_a2 = run_sequence(cls.pipeline, *cls.clip_a)
            cls.diag_a2 = cls.pipeline.diagnostics()
        cls.stdout = captured.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.pipeline = None

    def _check_outputs(self, outputs, clip):
        frames, labels = clip
        num_objects = int(labels.max())
        self.assertEqual(len(outputs), len(frames) - 1)
        for output in outputs:
            self.assertIsInstance(output, np.ndarray)
            self.assertEqual(output.dtype, np.uint8)
            self.assertEqual(output.shape, frames[0].shape[:2])
            self.assertLessEqual(int(output.max()), num_objects)
        # the objects are tracked (not lost) on these few frames
        for object_id in range(1, num_objects + 1):
            self.assertTrue((outputs[-1] == object_id).any(), f"object {object_id} lost")

    def test_no_stdout_output(self):
        self.assertEqual(self.stdout, "")

    def test_output_contract(self):
        self._check_outputs(self.out_a1, self.clip_a)
        self._check_outputs(self.out_b, self.clip_b)

    def test_start_resets_all_state(self):
        for first, second in zip(self.out_a1, self.out_a2):
            np.testing.assert_array_equal(first, second)
        self.assertEqual(json.dumps(self.diag_a1, sort_keys=True),
                         json.dumps(self.diag_a2, sort_keys=True))

    def test_two_pipelines_identical(self):
        other = build_pipeline(dict(self.config), weights_dir(), "cpu")
        outputs = run_sequence(other, *self.clip_a)
        for first, second in zip(self.out_a1, outputs):
            np.testing.assert_array_equal(first, second)
        self.assertEqual(json.dumps(self.diag_a1, sort_keys=True),
                         json.dumps(other.diagnostics(), sort_keys=True))

    def test_diagnostics(self):
        for diag, clip in ((self.diag_a1, self.clip_a), (self.diag_b, self.clip_b)):
            json.dumps(diag)
            frames, labels = clip
            steps = len(frames) - 1
            self.assertEqual(diag["frames"], steps)
            self.assertEqual(diag["num_objects"], int(labels.max()))
            gate = diag["gate"]
            self.assertEqual(gate["accepted"] + gate["rejected"], len(gate["best_similarity"]))
            self.assertEqual(sum(gate["histogram"]["counts"]), len(gate["best_similarity"]))
            self.assertEqual(len(gate["histogram"]["bin_edges"]), 201)
            self.assertEqual(gate["accepted"], diag["refinement"].get("accepted", 0))
            # DINO every frame (+ frame 0), one refiner call per frame
            self.assertEqual(diag["dino_calls"], steps + 1)
            self.assertEqual(diag["refiner_calls"], steps)
            memory = diag["memory"]
            for object_id, size in memory["bank_sizes"].items():
                self.assertEqual(memory["kv_entries"][object_id], [size])

    def test_model_inventory(self):
        inventory = self.pipeline.model_inventory()
        self.assertEqual(len(inventory), 3)
        for entry in inventory:
            self.assertEqual(set(entry), {"name", "params", "fp16_bytes", "module"})
            self.assertIsInstance(entry["module"], torch.nn.Module)
            self.assertGreater(entry["params"], 0)
            self.assertGreaterEqual(entry["fp16_bytes"], 2 * entry["params"])

    def test_smem_writes_keep_kv_aligned(self):
        """Short write interval and capacity so SMem acts within a few frames."""
        config = json.loads(json.dumps(self.config))
        config["memory"].update(long_term_interval=2, capacity=3)
        pipeline = build_pipeline(config, weights_dir(), "cpu")
        frames, labels = load_clip(num_frames=8)
        pipeline.start(frames[0], labels)
        for frame in frames[1:]:
            pipeline.step(frame)
            memory = pipeline.diagnostics()["memory"]
            for object_id, size in memory["bank_sizes"].items():
                self.assertEqual(memory["kv_entries"][object_id], [size])
                self.assertLessEqual(size, 3)
        memory = pipeline.diagnostics()["memory"]
        self.assertEqual(memory["write_frames"], [2, 4, 6])
        self.assertEqual(sum(memory["actions"].values()), 3 * 4)  # 3 writes x (bg + 3 objects)
        self.assertGreater(memory["writes"], 0)


class LightHQSamApiTest(_ApiContract, unittest.TestCase):
    config_name = "deaott__light_hq_sam"


class EfficientViTSamApiTest(_ApiContract, unittest.TestCase):
    config_name = "deaott__efficientvit_sam_l0"


if __name__ == "__main__":
    unittest.main()
