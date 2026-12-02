"""Confidence-triggered DINO schedule (pure logic, no models)."""
import unittest

from hqsmem.scheduler import FrameScheduler


class ConfidenceSchedulerTest(unittest.TestCase):
    def test_triggers(self):
        s = FrameScheduler(dino_interval=30, long_term_interval=30, dino_trigger="confidence",
                           confidence_threshold=0.85)
        plan = s.schedule(0)
        self.assertTrue(plan["dino_due"])
        self.assertFalse(s.schedule(1, min_confidence=0.95)["dino_due"])
        self.assertTrue(s.schedule(2, min_confidence=0.80)["dino_due"])       # low confidence
        self.assertFalse(s.schedule(3, min_confidence=0.99)["dino_due"])
        self.assertTrue(s.schedule(4, min_confidence=0.99, ids_changed=True)["dino_due"])
        for t in range(5, 30):
            self.assertFalse(s.schedule(t, min_confidence=0.99)["dino_due"], t)
        p30 = s.schedule(30, min_confidence=0.99)                              # memory write frame
        self.assertTrue(p30["dino_due"])
        self.assertTrue(p30["memory_allowed"])
        self.assertEqual(s.trigger_counts, {"first": 1, "low_confidence": 1, "objects_changed": 1,
                                            "memory_write": 1})

    def test_max_interval(self):
        s = FrameScheduler(dino_interval=5, long_term_interval=100, dino_trigger="confidence",
                           confidence_threshold=0.5)
        due = [t for t in range(0, 21) if s.schedule(t, min_confidence=0.99)["dino_due"]]
        self.assertEqual(due, [0, 5, 10, 15, 20])

    def test_interval_mode_unchanged(self):
        s = FrameScheduler(dino_interval=3, long_term_interval=30)
        due = [t for t in range(0, 11) if s.schedule(t, min_confidence=0.0)["dino_due"]]
        self.assertEqual(due, [0, 1, 4, 7, 10])

    def test_refine_every_frame_with_iou_policy(self):
        s = FrameScheduler(dino_interval=30, dino_trigger="confidence", skipped_frame_policy="iou_sam")
        s.schedule(0)
        p = s.schedule(1, min_confidence=0.99)
        self.assertFalse(p["dino_due"])
        self.assertTrue(p["run_segmenter"])


if __name__ == "__main__":
    unittest.main()


class ConfidencePipelineTest(unittest.TestCase):
    def test_dino_runs_only_when_triggered(self):
        import numpy as np
        from hqsmem.config import HQSMemConfig
        from hqsmem.pipeline import HQSMemPipeline

        class Encoder:
            calls = 0

            def encode(self, image):
                Encoder.calls += 1

            def pool(self, mask):
                return np.array([1.0, 0.0], dtype=np.float32)

        cfg = HQSMemConfig()
        cfg.scheduler.dino_trigger = "confidence"
        cfg.scheduler.confidence_threshold = 0.85
        cfg.dino.every_n_frames = 30
        cfg.memory.long_term_interval = 30
        pipe = HQSMemPipeline(cfg)
        labels = np.array([[0, 1]], dtype=np.uint8)
        pipe.initialize(labels, {0: np.array([1.0, 0.0], np.float32), 1: np.array([1.0, 0.0], np.float32)})
        enc = Encoder()
        img = np.zeros((1, 2, 3), dtype=np.uint8)
        confs = [0.99] * 9 + [0.5] + [0.99] * 25          # frames 1..35; low confidence at frame 10
        for c in confs:
            pipe.process_frame({"labels": labels, "confidence": {1: c}}, appearance_encoder=enc, image=img)
        # DINO already ran on frame 0 at initialize ("first"); then frame 10 (low confidence)
        # and frame 30 (memory write) only.
        self.assertEqual(Encoder.calls, 2)
        s = pipe.summary()
        self.assertEqual(s["dino_trigger"]["reasons"], {"first": 1, "low_confidence": 1, "memory_write": 1})
        self.assertEqual(s["tracker_confidence"]["frames"], 35)
