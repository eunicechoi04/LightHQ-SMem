"""SMem decisions mirrored on the real DMAOT per-object K/V memory over a long
synthetic run (DeAOT-T weights, tiny frames, CPU).

Checks after every frame that, for every object, the tracker's K/V entry ids
equal the SMem bank's entry ids, that each K/V slot holds the features of
the frame the bank says it holds, that capacity and the protected reference
entry are respected, that the assembled long-term memory equals the
concatenation of the per-object entries, and that DMAOT's legacy
``drop_memories`` is never used on the SMem path.
"""

import os
import unittest
from unittest import mock

import numpy as np
import torch

from hqsmem.config import HQSMemConfig
from hqsmem.kv import REFERENCE_ENTRY_ID
from hqsmem.pipeline import HQSMemPipeline
from tests.clip import weights_dir

FRAMES = 240
HEIGHT, WIDTH = 96, 128


class RandomDescriptorEncoder:
    """Stands in for DINOv2: half of the descriptors are noisy copies of a few
    recurring appearances (-> replace), half are novel random 32-d vectors
    (-> append, or evict_append once the bank is full)."""

    def __init__(self, seed=0, dims=32):
        self.rng = np.random.default_rng(seed)
        self.dims = dims
        self.prototypes = self.rng.normal(size=(4, dims))

    def encode(self, image):
        pass

    def _one(self):
        if self.rng.random() < 0.5:
            base = self.prototypes[self.rng.integers(len(self.prototypes))]
            return (base + 0.3 * self.rng.normal(size=self.dims)).astype(np.float32)
        return self.rng.normal(size=self.dims).astype(np.float32)

    def pool_many(self, masks):
        return [self._one() for _ in masks]


def synthetic_sequence(frames=FRAMES, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    for t in range(frames):
        image = np.stack([(128 + 90 * np.sin(xx / (11 + c) + t / 7) * np.cos(yy / 9 - c))
                          for c in range(3)], -1)
        image = np.clip(image + rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)
        labels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        x0 = 10 + int(30 * (1 + np.sin(t / 15)))
        labels[20:60, x0:x0 + 30] = 1
        if not 80 <= t < 110:  # object 2 leaves the scene for 30 frames
            y0 = 40 + int(20 * np.cos(t / 10))
            labels[y0:y0 + 25, 80:115] = 2
        if t % 7 != 3:  # object 3: tiny, on the 1/16 memory grid only sometimes
            c0 = 8 + (t % 9)
            labels[11:15, c0:c0 + 3] = 3
        yield image, labels


def fingerprint(entry):
    """Scalar summary of one per-object K/V frame entry (first layer K)."""
    return float(entry[0][0].double().sum())


class SMemKVAlignmentTest(unittest.TestCase):
    def test_long_run_alignment(self):
        if not os.path.isfile(os.path.join(weights_dir(), "trackers/DeAOTT_PRE_YTB_DAV.pth")):
            raise unittest.SkipTest("DeAOT-T weights not available")
        from hqsmem.tracker import DeAOTTracker
        from networks.engines.dm_aot_engine import DMAOTEngine

        torch.manual_seed(0)
        config = HQSMemConfig()
        config.memory.long_term_interval = 2
        tracker = DeAOTTracker("deaott", weights_dir(), "cpu",
                               capacity=config.memory.capacity,
                               interval=config.memory.long_term_interval,
                               short_gap=config.memory.short_term_gap)
        core = HQSMemPipeline(config)
        encoder = RandomDescriptorEncoder()
        capacity = config.memory.capacity

        def legacy_drop(*args, **kwargs):
            raise AssertionError("drop_memories used on the SMem path")

        sequence = synthetic_sequence()
        image0, labels0 = next(sequence)
        prints = {}  # (object id, entry id, source frame) -> fingerprint
        actions = {}
        with mock.patch.object(DMAOTEngine, "drop_memories", legacy_drop), \
                torch.inference_mode():
            reference_ids = tracker.start(image0, labels0)
            self.assertTrue({0, 1, 2} <= reference_ids)
            core.initialize(labels0, {i: encoder.pool_many([None])[0] for i in range(4)},
                            reference_object_ids=reference_ids)
            engine = tracker.sub_engines[0]
            for object_id in reference_ids:
                prints[(object_id, REFERENCE_ENTRY_ID, 0)] = fingerprint(
                    engine.object_memories[object_id][-1])

            for t, (image, labels) in enumerate(sequence, start=1):
                tracker.predict(image)
                _, commit, diagnostics = core.process_frame(
                    {"labels": labels}, appearance_encoder=encoder, image=image,
                    memory_eligibility=tracker.memory_grid_object_ids)
                decisions = diagnostics.memory_decisions
                if t % config.memory.long_term_interval:
                    self.assertEqual(decisions, {})
                tracker.commit(commit, memory_decisions=decisions)

                for object_id, decision in decisions.items():
                    actions[decision["action"]] = actions.get(decision["action"], 0) + 1
                    position = engine.object_memory_ids[object_id].index(decision["entry_id"])
                    prints[(object_id, decision["entry_id"], t)] = fingerprint(
                        engine.object_memories[object_id][position])

                total_tokens = 0
                for object_id in range(4):
                    kv_ids = engine.object_memory_ids[object_id]
                    entries = engine.object_memories[object_id]
                    self.assertEqual(len(kv_ids), len(entries))
                    bank = core.memory.banks.get(object_id)
                    bank_ids = [] if bank is None else bank.entry_ids
                    self.assertEqual(sorted(kv_ids), sorted(bank_ids), f"object {object_id} t={t}")
                    self.assertLessEqual(len(kv_ids), capacity)
                    if object_id in reference_ids:
                        self.assertIn(REFERENCE_ENTRY_ID, kv_ids)
                        self.assertTrue(bank.entries[0].protected)
                    elif bank is not None:
                        self.assertFalse(any(e.protected for e in bank.entries))
                    for entry in ([] if bank is None else bank.entries):
                        position = kv_ids.index(entry.entry_id)
                        self.assertEqual(
                            fingerprint(entries[position]),
                            prints[(object_id, entry.entry_id, entry.source_frame)],
                            f"object {object_id} entry {entry.entry_id} t={t}")
                    total_tokens += sum(len(entry[0][0]) for entry in entries)
                self.assertEqual(tracker.long_term_tokens(), [total_tokens])

        # The run exercised every SMem action, filled the banks, and skipped
        # objects that were absent or off the memory grid.
        for action in ("append", "replace", "evict_append"):
            self.assertGreater(actions.get(action, 0), 0, actions)
        for object_id in (0, 1, 2):
            self.assertEqual(len(core.memory.banks[object_id].entries), capacity)
        self.assertGreater(core.counters["memory_skipped"].get("not_on_memory_grid", 0), 0)


if __name__ == "__main__":
    unittest.main()
