"""Export probe: the exported tracker networks reproduce the live DMAOT engine,
every exported module shares the live pipeline's parameters, traces with
torch.jit.trace, and (evaluator gate) the exported networks cover >= 99% of
the pipeline's weight bytes. Small shapes (360x640 frames) on CPU."""

import importlib.util
import json
import os
import unittest

import numpy as np
import torch

from hqsmem.api import build_pipeline
from tests.clip import REPO_ROOT, load_clip, weights_dir

EVALUATOR_GATES = os.path.join(os.path.dirname(REPO_ROOT), "evaluator", "gates.py")
CONFIGS = ("deaott__light_hq_sam", "deaott__efficientvit_sam_l0")


def reachable_tensors(root):
    """Every tensor reachable from ``root`` through the same edges as the
    evaluator's ``gates._iter_objects`` (module children / params / buffers,
    containers, ``__dict__``, ``__slots__``), but breadth-first and without a
    depth cut-off. (The evaluator's depth-first walk with max_depth=12 reaches
    only part of the module tree, since every module level costs two hops via
    ``__dict__['_modules']``, which it explores first.)"""
    import collections

    import torch.nn as nn

    seen, queue, tensors = set(), collections.deque([root]), []
    while queue:
        obj = queue.popleft()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            tensors.append(obj)
            continue
        if isinstance(obj, (np.ndarray, str, bytes, int, float, bool, type(None))):
            continue
        children = []
        if isinstance(obj, nn.Module):
            children += list(obj.children())
            children += list(obj.parameters(recurse=False)) + list(obj.buffers(recurse=False))
        if isinstance(obj, dict):
            children += list(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            children += list(obj)
        else:
            d = getattr(obj, "__dict__", None)
            children += list(d.values()) if isinstance(d, dict) else []
            slots = getattr(type(obj), "__slots__", ())
            for slot in slots if isinstance(slots, (list, tuple)) else ():
                if hasattr(obj, slot):
                    children.append(getattr(obj, slot))
        for child in children:
            if callable(child) and not isinstance(child, nn.Module) and not hasattr(child, "__dict__"):
                continue
            queue.append(child)
    return tensors


def _weights_present(*paths):
    return all(os.path.isfile(os.path.join(weights_dir(), p)) for p in paths)


class TrackerNetworksMatchEngine(unittest.TestCase):
    def test_step_and_memory_write_match_engine(self):
        if not _weights_present("trackers/DeAOTT_PRE_YTB_DAV.pth"):
            raise unittest.SkipTest("DeAOT-T weights not available")
        from hqsmem.tracker import DeAOTTracker
        from networks.layers.basic import seq_to_2d
        from utils.image import one_hot_mask

        frames, labels = load_clip(num_frames=5)
        tracker = DeAOTTracker("deaott", weights_dir(), "cpu")
        nets = tracker.networks()
        with torch.inference_mode():
            tracker.start(frames[0], labels)
            for t in (1, 2, 3):
                prediction = tracker.predict(frames[t])
                decisions = {}
                if t == 2:  # a second long-term frame for every object
                    decisions = {i: {"action": "append", "entry_id": 2, "evicted_entry_id": None}
                                 for i in tracker.memory_grid_object_ids(prediction["labels"])}
                tracker.commit(prediction["labels"], memory_decisions=decisions)
            self.assertGreater(tracker.long_term_tokens()[0], 1.5 * np.prod(
                tracker.sub_engines[0].enc_size_2d))

            memories = tracker.memory_tensors()
            x = tracker.preprocess(frames[4])
            outputs = nets["step"](x, *memories)
            prediction = tracker.predict(frames[4])
            engine = tracker.sub_engines[0]
            num_classes = tracker.object_num + 1
            torch.testing.assert_close(outputs[0][:, :num_classes],
                                       engine.pred_id_logits[:, :num_classes],
                                       rtol=1e-4, atol=1e-4)
            curr = engine.curr_lstt_output[1]
            cursor = 1
            curr_id_values = []
            for layer, (curr_k, curr_v, _, curr_id_v) in enumerate(curr):
                torch.testing.assert_close(outputs[cursor], curr_k, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(outputs[cursor + 1], curr_v, rtol=1e-4, atol=1e-4)
                cursor += 2
                if layer > 0:
                    torch.testing.assert_close(outputs[cursor], curr_id_v, rtol=1e-4, atol=1e-4)
                    curr_id_values.append(outputs[cursor])
                    cursor += 1
            self.assertEqual(cursor, len(outputs))

            committed = tracker._labels_at_input_size(prediction["labels"])
            one_hot = one_hot_mask(committed, tracker.model.max_obj_num)
            fused = nets["memory_write"](one_hot, *curr_id_values)
            tracker.commit(prediction["labels"], memory_decisions={})
            short_term = engine.short_term_memories_list[-1]
            for layer, id_v in enumerate(fused):
                torch.testing.assert_close(seq_to_2d(id_v, engine.enc_size_2d),
                                           short_term[layer][3], rtol=1e-4, atol=1e-4)


class _ExportProbe:
    config_name = None

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(REPO_ROOT, "configs", cls.config_name + ".json")) as f:
            config = json.load(f)
        try:
            cls.pipeline = build_pipeline(config, weights_dir(), "cpu")
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc))
        from hqsmem.export_probe import export_networks

        cls.networks = export_networks(cls.pipeline, frame_size=(360, 640), num_objects=2)

    @classmethod
    def tearDownClass(cls):
        cls.pipeline = cls.networks = None

    def test_networks_listed(self):
        self.assertEqual([name for name, _, _ in self.networks],
                         ["tracker_step", "tracker_memory_write", "refiner_image_encoder",
                          "refiner_prompt_decoder", "dino"])

    def test_shares_live_parameters_and_traces(self):
        live = {id(p) for module in self.pipeline.networks().values() for p in module.parameters()}
        for name, module, example in self.networks:
            with self.subTest(network=name):
                self.assertIsInstance(example, tuple)
                for tensor in example:
                    self.assertIsInstance(tensor, torch.Tensor)
                    self.assertEqual(tensor.device.type, "cpu")
                    self.assertFalse(tensor.is_inference())
                params = list(module.parameters())
                self.assertTrue(params)
                self.assertTrue(all(id(p) in live for p in params))
                module = module.eval()
                with torch.no_grad():
                    outputs = module(*example)
                    traced = torch.jit.trace(module, example, check_trace=False)
                    replay = traced(*example)
                outputs = outputs if isinstance(outputs, tuple) else (outputs,)
                replay = replay if isinstance(replay, tuple) else (replay,)
                self.assertTrue(all(isinstance(o, torch.Tensor) for o in outputs))
                for a, b in zip(outputs, replay):
                    torch.testing.assert_close(a, b)

    def test_export_coverage_gate(self):
        """The evaluator's gate: after tracing every exported network, at most
        1% of the pipeline's weight bytes may live outside them."""
        if not os.path.isfile(EVALUATOR_GATES):
            raise unittest.SkipTest("evaluator gates.py not found")
        spec = importlib.util.spec_from_file_location("evaluator_gates", EVALUATOR_GATES)
        gates = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gates)
        covered = set()
        for _, module, example in self.networks:
            module = module.eval()
            for p in list(module.parameters()) + list(module.buffers()):
                covered.add(p.untyped_storage().data_ptr())
            with torch.no_grad():
                torch.jit.trace(module, tuple(example), check_trace=False)
        total = uncovered = 0
        seen = set()
        for obj in gates._iter_objects(self.pipeline):
            if isinstance(obj, torch.Tensor):
                key = obj.untyped_storage().data_ptr()
                if key in seen:
                    continue
                seen.add(key)
                size = gates._tensor_fp16_bytes(obj)
                total += size
                if key not in covered:
                    uncovered += size
        self.assertLessEqual(uncovered / total, 0.01, (uncovered, total))
        self.assertTrue(gates.weight_accounting(self.pipeline)["ok"])

        # Same check over *all* reachable tensors (see reachable_tensors).
        total = uncovered = 0
        seen = set()
        for tensor in reachable_tensors(self.pipeline):
            key = tensor.untyped_storage().data_ptr()
            if key in seen:
                continue
            seen.add(key)
            size = gates._tensor_fp16_bytes(tensor)
            total += size
            uncovered += 0 if key in covered else size
        live_bytes = sum(entry["fp16_bytes"] for entry in self.pipeline.model_inventory())
        self.assertGreaterEqual(total, live_bytes)
        self.assertLessEqual(uncovered / total, 0.01, (uncovered, total))
        self.assertLessEqual(total, gates.WEIGHT_BUDGET_BYTES)


class LightHQSamExportTest(_ExportProbe, unittest.TestCase):
    config_name = "deaott__light_hq_sam"


class EfficientViTSamExportTest(_ExportProbe, unittest.TestCase):
    config_name = "deaott__efficientvit_sam_l0"


if __name__ == "__main__":
    unittest.main()
