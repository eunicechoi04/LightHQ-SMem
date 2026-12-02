"""Evaluator-facing API (the only entry point the evaluator imports).

    pipeline = build_pipeline(config, weights_dir, device)
    pipeline.start(frame0_rgb_uint8, labels0_uint8)    # resets all per-sequence state
    labels_t = pipeline.step(frame_t_rgb_uint8)         # one frame, uint8 HxW, 0..N
    pipeline.diagnostics()                              # JSON-serialisable counters
    pipeline.model_inventory()                          # per network size

One ``step`` processes exactly one frame using only past frames (online); no
timing, file I/O or network access happens inside ``start``/``step``. The
code path is identical on "cpu" and "cuda"; only tensor placement differs.
"""

import os

import numpy as np
import torch

from .appearance import DinoAppearanceEncoder
from .config import HQSMemConfig
from .pipeline import HQSMemPipeline
from .refiners import build_refiner
from .tracker import DeAOTTracker


def build_pipeline(config, weights_dir, device):
    """``config``: dict, HQSMemConfig, or path to a JSON/YAML config file.
    ``weights_dir``: directory with trackers/, refiners/, dino/ (see README).
    ``device``: torch device string ("cpu", "cuda", "cuda:0", ...)."""
    return Pipeline(HQSMemConfig.from_any(config), os.fspath(weights_dir), device)


def _fp16_bytes(tensor):
    if tensor.is_floating_point():
        return tensor.numel() * 2
    return tensor.numel() * tensor.element_size()


class Pipeline:
    """HQ-SMem: DeAOT tracker + SAM-family refiner + DINOv2 gate + SMem."""

    def __init__(self, config, weights_dir, device):
        self.config = config.validate()
        self.device = torch.device(device)
        cfg = self.config
        self.tracker = DeAOTTracker(
            cfg.model.tracker, weights_dir, self.device,
            longest_edge=cfg.model.tracker_longest_edge,
            capacity=cfg.memory.capacity,
            interval=cfg.memory.long_term_interval,
            short_gap=cfg.memory.short_term_gap,
            checkpoint=cfg.model.tracker_checkpoint,
        )
        # Refinement only runs when DINO is enabled (the refiner is gated by
        # DINO, or by IoU on DINO-skipped frames), so the refiner and DINO
        # are only built when they can be used.
        self.refiner = None
        self.appearance = None
        if cfg.enable_dino:
            self.refiner = build_refiner(cfg.model.segmenter, weights_dir, self.device,
                                         num_proposals=cfg.refiner.num_proposals,
                                         checkpoint=cfg.model.segmenter_checkpoint,
                                         image_size=cfg.refiner.image_size)
            self.appearance = DinoAppearanceEncoder(
                os.path.join(weights_dir, "dino", cfg.dino.model), self.device,
                longest_edge=cfg.dino.longest_edge, patch_size=cfg.dino.patch_size,
                dimensions=cfg.dino.dimensions)
        self.tracker.compute_confidence = cfg.scheduler.dino_trigger == "confidence"
        self.core = HQSMemPipeline(cfg)
        self.num_objects = None
        self.frame_shape = None

    # ------------------------------------------------------------- lifecycle
    @staticmethod
    def _check_frame(frame, shape=None):
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 \
                or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be an HxWx3 uint8 RGB numpy array")
        if shape is not None and frame.shape[:2] != shape:
            raise ValueError(f"frame size {frame.shape[:2]} differs from the first frame {shape}")
        return np.ascontiguousarray(frame)

    @torch.inference_mode()
    def start(self, frame, labels):
        """First frame and its label map (uint8 HxW, 0 = background, objects
        1..N). Fully resets every piece of per-sequence state."""
        frame = self._check_frame(frame)
        labels = np.asarray(labels)
        if labels.shape != frame.shape[:2]:
            raise ValueError("labels must be HxW, matching the frame")
        if labels.dtype != np.uint8:
            if labels.min(initial=0) < 0 or labels.max(initial=0) > 255:
                raise ValueError("labels must be in 0..255")
            labels = labels.astype(np.uint8)
        labels = np.ascontiguousarray(labels)
        # Ids absent from frame 0 (gaps in 1..N) are allowed: the tracker
        # simply has no memory for them.
        self.num_objects = int(labels.max(initial=0))
        self.frame_shape = frame.shape[:2]
        self.core.reset()
        if self.refiner is not None:
            self.refiner.reset()
        if self.appearance is not None:
            self.appearance.reset()
        if self.num_objects == 0:
            return
        reference_ids = self.tracker.start(frame, labels)
        descriptors = None
        if self.appearance is not None:
            self.appearance.encode(frame)
            ids = sorted(int(i) for i in np.unique(labels))
            descriptors = dict(zip(ids, self.appearance.pool_many([labels == i for i in ids])))
        self.core.initialize(labels, descriptors, reference_object_ids=reference_ids)

    @torch.inference_mode()
    def step(self, frame):
        """Next frame -> uint8 HxW label map (values 0..N) at input resolution."""
        if self.frame_shape is None:
            raise RuntimeError("start() must be called before step()")
        frame = self._check_frame(frame, self.frame_shape)
        if self.num_objects == 0:
            return np.zeros(self.frame_shape, dtype=np.uint8)
        prediction = self.tracker.predict(frame)
        output, commit, diagnostics = self.core.process_frame(
            prediction,
            segmenter=self.refiner,
            appearance_encoder=self.appearance,
            image=frame,
            memory_eligibility=self.tracker.memory_grid_object_ids,
        )
        # SMem path: always a dict (possibly empty), so the engine never falls
        # back to DMAOT's fixed-gap memory with drop_memories. enable_smem =
        # False is the DMAOT-memory ablation (legacy path, decisions=None).
        decisions = diagnostics.memory_decisions if self.config.enable_smem else None
        self.tracker.commit(commit, memory_decisions=decisions)
        return np.ascontiguousarray(output, dtype=np.uint8)

    # ----------------------------------------------------------- inspection
    def diagnostics(self):
        """Per-sequence counters (JSON-serialisable)."""
        summary = self.core.summary()
        summary["config_name"] = self.config.name
        summary["num_objects"] = self.num_objects
        memory = summary["memory"]
        if self.num_objects and self.tracker.sub_engines:
            memory["kv_entries"] = {
                str(object_id): [int(c) for c in self.tracker.kv_entry_counts(object_id)]
                for object_id in range(self.num_objects + 1)}
            memory["long_term_tokens"] = self.tracker.long_term_tokens()
        return summary

    def networks(self):
        """Top-level networks: name -> nn.Module (live objects)."""
        nets = dict(self.tracker.modules())
        if self.refiner is not None:
            nets.update(self.refiner.modules())
        if self.appearance is not None:
            nets.update(self.appearance.modules())
        return nets

    def model_inventory(self):
        """One entry per network: name, parameter count, fp16 bytes of its
        parameters and buffers (unique storages), and the live module."""
        inventory = []
        for name, module in self.networks().items():
            seen = set()
            fp16_bytes = 0
            for tensor in list(module.parameters()) + list(module.buffers()):
                key = tensor.untyped_storage().data_ptr()
                if key in seen:
                    continue
                seen.add(key)
                fp16_bytes += _fp16_bytes(tensor)
            inventory.append({
                "name": name,
                "params": int(sum(p.numel() for p in module.parameters())),
                "fp16_bytes": int(fp16_bytes),
                "module": module,
            })
        return inventory
