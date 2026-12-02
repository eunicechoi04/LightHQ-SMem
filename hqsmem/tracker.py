"""DeAOT (DMAOT engine) tracker wrapper with strict checkpoint loading and
SMem-driven long-term memory."""

import importlib
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _paths  # noqa: F401  (puts DMAOT on sys.path)
from .kv import REFERENCE_ENTRY_ID

# config.model.tracker -> (DMAOT model config module, canonical checkpoint)
TRACKER_VARIANTS = {
    "deaott": ("dm_deaott", "trackers/DeAOTT_PRE_YTB_DAV.pth"),
    "deaots": ("dm_deaots", "trackers/DeAOTS_PRE_YTB_DAV.pth"),
    "deaotl": ("dm_deaotl", "trackers/DeAOTL_PRE_YTB_DAV.pth"),
    "swinb_deaotl": ("swinb_dm_deaotl",
                     "trackers/SwinB_DeAOTL_PRE_YTB_DAV_VIP_MOSE_OVIS_LASOT_GOT.pth"),
}

IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_weight_path(weights_dir, override, canonical):
    path = override or canonical
    if not os.path.isabs(path):
        path = os.path.join(weights_dir, path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def build_engine_config(model_config_name, longest_edge, capacity, interval, short_gap):
    """DMAOT engine config without side effects.

    ``configs.pre_ytb_dav.EngineConfig`` creates result/log directories in the
    working directory (``init_dir``); the base ``DefaultEngineConfig`` does not.
    """
    module = importlib.import_module("configs.models." + model_config_name)
    if not os.path.abspath(module.__file__).startswith(_paths.DMAOT_PACKAGE + os.sep):
        raise ImportError(
            f"configs.models.{model_config_name} resolved to {module.__file__}, "
            "not the DMAOT fork; another 'configs' package shadows it")
    from configs.default import DefaultEngineConfig

    cfg = DefaultEngineConfig("hqsmem", model_config_name)
    cfg.TEST_MAX_SHORT_EDGE = None
    cfg.TEST_MAX_LONG_EDGE = longest_edge
    cfg.TEST_FLIP = False
    cfg.TEST_MULTISCALE = [1]
    cfg.TEST_LONG_TERM_MEM_MAX = capacity
    cfg.TEST_LONG_TERM_MEM_GAP = interval
    cfg.TEST_SHORT_TERM_MEM_GAP = short_gap
    cfg.PATCH_TEST_LONG_TERM_MEM_MAX = 999999
    cfg.PATCH_WISED_DROP_MEMORIES = False
    return cfg


def extract_model_state_dict(checkpoint):
    """Model weights from a DMAOT training checkpoint ({'state_dict',
    'optimizer', 'scaler'}) or a bare state dict; strips 'module.'."""
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else None
    if not isinstance(state_dict, dict):
        raise RuntimeError("checkpoint does not contain a state dict")
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value
    return cleaned


def load_state_dict_strict(model, state_dict, source):
    """load_state_dict(strict=True) with a readable error listing the keys."""
    expected = set(model.state_dict().keys())
    provided = set(state_dict.keys())
    missing = sorted(expected - provided)
    unexpected = sorted(provided - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint {source} does not match the model: "
            f"{len(missing)} missing keys {missing[:8]}, "
            f"{len(unexpected)} unexpected keys {unexpected[:8]}")
    model.load_state_dict(state_dict, strict=True)


def tracker_input_size(height, width, max_long_edge, align_corners, max_stride=16):
    """Replicates ``dataloaders.video_transforms.MultiRestrictSize`` (no short-edge
    limit, scale 1): downscale so the long edge <= max_long_edge, then snap
    to the stride grid (``k*16+1`` with align_corners, ``k*16`` otherwise)."""
    new_h, new_w = float(height), float(width)
    if max_long_edge is not None:
        long_edge = max(new_h, new_w)
        if long_edge > max_long_edge:
            scale = float(max_long_edge) / long_edge
            new_h, new_w = scale * new_h, scale * new_w
    new_h, new_w = int(new_h), int(new_w)
    if align_corners:
        if (new_h - 1) % max_stride != 0:
            new_h = int(np.around((new_h - 1) / max_stride) * max_stride + 1)
        if (new_w - 1) % max_stride != 0:
            new_w = int(np.around((new_w - 1) / max_stride) * max_stride + 1)
    else:
        if new_h % max_stride != 0:
            new_h = int(np.around(new_h / max_stride) * max_stride)
        if new_w % max_stride != 0:
            new_w = int(np.around(new_w / max_stride) * max_stride)
    return new_h, new_w


MEMORY_TENSORS_PER_LAYER = ("long_k", "long_v", "long_id_v", "short_k", "short_v", "short_id_v")


def _check_deaot(aot):
    from networks.layers.transformer import DualBranchGPM

    if not isinstance(aot.LSTT, DualBranchGPM):
        raise TypeError("only DeAOT models (DualBranchGPM LSTT) are supported")


class TrackerStepNet(nn.Module):
    """One DeAOT propagation step with fixed-size memories as inputs: what
    ``DMAOTEngine.match_propogate_one_frame`` + ``decode_current_logits`` run
    per frame (encoder, LSTT, FPN decoder), shaped for export.

    Inputs: ``image`` (1, 3, H, W) normalised, then per LSTT layer the six
    tensors of ``MEMORY_TENSORS_PER_LAYER``: long-term K (T, 1, Ck), V and
    ID-V (T, 1, Cv) with T = memory frames x h*w, and short-term K
    (1, Ck, h, w), V and ID-V (1, Cv, h, w). (DeAOT's K_id is always None;
    the sine position embedding is unused by DeAOT's propagation layers.)

    Outputs: ``logits`` (1, max_obj+1, H/4, W/4) before removing unused ids,
    then per layer the current frame's K (h*w, 1, Ck) and V (h*w, 1, Cv) and,
    for layers >= 1, the ID branch input (h*w, 1, C) needed to write memory.
    """

    def __init__(self, aot):
        super().__init__()
        _check_deaot(aot)
        self.aot = aot
        self.num_layers = len(aot.LSTT.layers)

    def forward(self, image, *memories):
        if len(memories) != 6 * self.num_layers:
            raise ValueError(f"expected {6 * self.num_layers} memory tensors")
        enc_embs = self.aot.encode_image(image)
        h, w = enc_embs[-1].shape[-2:]
        long_term, short_term = [], []
        for layer in range(self.num_layers):
            lk, lv, lid, sk, sv, sid = memories[6 * layer:6 * layer + 6]
            long_term.append([lk, lv, None, lid])
            short_term.append([sk, sv, None, sid])
        lstt_embs, curr_memories, _, _ = self.aot.LSTT_forward(
            enc_embs, long_term, short_term, None, pos_emb=None, size_2d=(h, w))
        outputs = [self.aot.decode_id_logits(lstt_embs, enc_embs)]
        for curr_k, curr_v, _, curr_id_v in curr_memories:
            outputs.extend([curr_k, curr_v])
            if curr_id_v is not None:
                outputs.append(curr_id_v)
        return tuple(outputs)


class TrackerMemoryWriteNet(nn.Module):
    """Identity encoding of the committed (teacher-forced) mask, run once per
    frame by ``update_short_term_memory``: the patch-wise ID bank and each
    layer's ``fuse_key_value_id``.

    Inputs: ``one_hot`` (1, max_obj+1, H, W) float, then for layers >= 1 the
    ID branch input returned by :class:`TrackerStepNet`. Outputs: per layer
    the fused ID-V (h*w, 1, Cv) stored with the frame's K/V.
    """

    def __init__(self, aot):
        super().__init__()
        _check_deaot(aot)
        self.aot = aot

    def forward(self, one_hot, *curr_id_values):
        id_emb = self.aot.get_id_emb(one_hot)
        n, c, h, w = id_emb.shape
        id_emb = id_emb.view(n, c, h * w).permute(2, 0, 1)
        outputs = []
        for index, layer in enumerate(self.aot.LSTT.layers):
            value = None if index == 0 else curr_id_values[index - 1]
            _, id_v = layer.fuse_key_value_id(None, value, id_emb)
            outputs.append(id_v)
        return tuple(outputs)


class DeAOTTracker:
    """One DMDeAOT inference engine. Frames are HxWx3 uint8 RGB; label maps are
    HxW integer arrays at the original resolution."""

    def __init__(self, variant, weights_dir, device, longest_edge=1040, capacity=10,
                 interval=30, short_gap=2, checkpoint=""):
        if variant not in TRACKER_VARIANTS:
            raise ValueError(f"unknown tracker variant {variant}")
        from networks.engines import build_engine
        from networks.layers.attention import LocalGatedPropagation
        from networks.models import build_vos_model

        model_config_name, canonical = TRACKER_VARIANTS[variant]
        self.variant = variant
        # Per-object confidence is only computed when a confidence-triggered schedule needs it.
        self.compute_confidence = False
        self.device = torch.device(device)
        self.cfg = build_engine_config(model_config_name, longest_edge, capacity,
                                       interval, short_gap)
        self.checkpoint_path = resolve_weight_path(weights_dir, checkpoint, canonical)
        self.model = build_vos_model(self.cfg.MODEL_VOS, self.cfg)
        checkpoint_data = torch.load(self.checkpoint_path, map_location="cpu",
                                     weights_only=False)
        load_state_dict_strict(self.model, extract_model_state_dict(checkpoint_data),
                               self.checkpoint_path)
        del checkpoint_data
        self.model = self.model.to(self.device).eval()
        for module in self.model.modules():
            if isinstance(module, LocalGatedPropagation) and module.enable_corr:
                raise RuntimeError("spatial-correlation CUDA path must be disabled")
        self.engine = build_engine(
            self.cfg.MODEL_ENGINE,
            phase="eval",
            aot_model=self.model,
            gpu_id=0,
            short_term_mem_skip=self.cfg.TEST_SHORT_TERM_MEM_GAP,
            long_term_mem_gap=self.cfg.TEST_LONG_TERM_MEM_GAP,
            max_len_long_term=self.cfg.TEST_LONG_TERM_MEM_MAX,
        )
        self.align_corners = self.cfg.MODEL_ALIGN_CORNERS
        self.longest_edge = longest_edge
        self.object_num = 0
        self.original_size = None

    # ----------------------------------------------------------------- helpers
    def preprocess(self, frame):
        height, width = frame.shape[:2]
        new_h, new_w = tracker_input_size(height, width, self.longest_edge, self.align_corners)
        if (new_h, new_w) != (height, width):
            frame = cv2.resize(frame, dsize=(new_w, new_h), interpolation=cv2.INTER_CUBIC)
        x = (frame.astype(np.float32) / 255.0 - IMAGE_MEAN) / IMAGE_STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        return x.to(self.device)

    def _labels_at_input_size(self, labels):
        tensor = torch.from_numpy(np.ascontiguousarray(labels).astype(np.float32))[None, None]
        return F.interpolate(tensor.to(self.device), size=self.engine.input_size_2d,
                             mode="nearest")

    @property
    def sub_engines(self):
        return self.engine.aot_engines

    # --------------------------------------------------------------- lifecycle
    @torch.inference_mode()
    def start(self, frame, labels):
        """Restart the engine (drops every sub-engine and all memories) and add
        the reference frame. Returns the set of object ids (incl. 0) that
        received a protected reference K/V entry (in any sub-engine; only the
        background lives in more than one)."""
        self.engine.restart_engine()
        self.object_num = int(labels.max())
        self.original_size = labels.shape[:2]
        x = self.preprocess(frame)
        mask = torch.from_numpy(np.ascontiguousarray(labels).astype(np.float32))[None, None]
        mask = F.interpolate(mask.to(self.device), size=x.shape[-2:], mode="nearest")
        self.engine.add_reference_frame(x, mask, frame_step=0, obj_nums=self.object_num)
        reference_ids = set()
        for object_id in range(self.object_num + 1):
            if any(REFERENCE_ENTRY_ID in ids for ids in self.kv_entry_ids(object_id)):
                reference_ids.add(object_id)
        return reference_ids

    @torch.inference_mode()
    def predict(self, frame):
        """Propagate one frame. Returns ``{'labels', 'probabilities'}`` where
        labels is an (H, W) uint8 map and probabilities a lazy callable
        returning the (N+1, H, W) softmax at the original resolution."""
        height, width = frame.shape[:2]
        x = self.preprocess(frame)
        self.engine.match_propogate_one_frame(x)
        logits = self._decode_logits((height, width))
        labels = torch.argmax(logits, dim=1)[0].to(torch.uint8).cpu().numpy()

        def probabilities():
            return torch.softmax(logits, dim=1)[0].cpu().numpy()

        out = {"labels": labels, "probabilities": probabilities}
        if self.compute_confidence:
            out["confidence"] = self._confidence(logits)
        return out

    def _confidence(self, logits):
        """Per object: mean softmax probability of the object inside its own argmax
        region, computed on a 4x-subsampled grid (about the decoder's resolution)."""
        small = logits[:, :, ::4, ::4]
        prob = torch.softmax(small, dim=1)[0]
        lab = torch.argmax(prob, dim=0)
        conf = {}
        for object_id in range(1, prob.shape[0]):
            m = lab == object_id
            n = int(m.sum())
            conf[object_id] = float(prob[object_id][m].mean()) if n else None
        return conf

    def _decode_logits(self, output_size):
        num_classes = self.object_num + 1
        if len(self.engine.aot_engines) == 1:
            # Identical to engine.decode_current_logits(output_size)[:, :N+1]:
            # bilinear interpolation is per-channel and the unused identities
            # are set to -1e10 (never the argmax, zero softmax mass).
            logits = self.engine.decode_current_logits(None)[:, :num_classes]
            return F.interpolate(logits, size=output_size, mode="bilinear",
                                 align_corners=self.align_corners)
        return self.engine.decode_current_logits(output_size)[:, :num_classes]

    def _grid_ids(self, labels_at_input):
        """Object ids with at least one cell on the K/V memory grid, using the
        exact downsampling chain of DMAOT's update_long_term_memory."""
        h, w = self.engine.enc_size_2d
        grid = F.interpolate(labels_at_input, size=(h, w))
        return {int(v) for v in torch.unique(grid).cpu().tolist()}

    @torch.inference_mode()
    def memory_grid_object_ids(self, labels):
        labels_at_input = F.interpolate(self._labels_at_input_size(labels),
                                        size=self.engine.input_size_2d)
        return self._grid_ids(labels_at_input)

    @torch.inference_mode()
    def commit(self, labels, memory_decisions=None):
        """Teacher forcing: write ``labels`` (the committed, refined map) into
        short-term memory, and apply SMem decisions (dict: global object id ->
        decision) to long-term memory. ``None`` uses DMAOT's legacy
        fixed-gap memory instead of SMem."""
        committed = self._labels_at_input_size(labels)
        applied = self.engine.update_memory(committed, memory_decisions=memory_decisions)
        if memory_decisions:
            expected = sum(
                len(self.sub_engines) if object_id == 0 else 1
                for object_id in memory_decisions)
            if applied != expected:
                raise RuntimeError(
                    f"tracker applied {applied} of {expected} SMem decisions")
        return applied

    # ------------------------------------------------------------- inspection
    def _locate(self, object_id):
        if object_id == 0:
            return [(engine, 0) for engine in self.sub_engines]
        per_engine = self.engine.max_aot_obj_num
        index = (object_id - 1) // per_engine
        return [(self.sub_engines[index], (object_id - 1) % per_engine + 1)]

    def kv_entry_ids(self, object_id):
        """Long-term K/V entry ids for a global object id, one list per
        sub-engine holding that object (background lives in every engine)."""
        return [list(engine.object_memory_ids[local]) for engine, local in self._locate(object_id)]

    def kv_entry_counts(self, object_id):
        return [len(engine.object_memories[local]) for engine, local in self._locate(object_id)]

    def long_term_tokens(self):
        """Number of long-term memory tokens per sub-engine (all objects)."""
        return [int(engine.long_term_memories[0][0].shape[0]) for engine in self.sub_engines]

    def memory_tensors(self, engine_index=0):
        """The live engine's memories in :class:`TrackerStepNet` input order."""
        engine = self.sub_engines[engine_index]
        tensors = []
        for (lk, lv, _, lid), (sk, sv, _, sid) in zip(engine.long_term_memories,
                                                      engine.short_term_memories):
            tensors.extend([lk, lv, lid, sk, sv, sid])
        return tensors

    def networks(self):
        """Per-frame networks (sharing this tracker's parameters)."""
        return {"step": TrackerStepNet(self.model).eval(),
                "memory_write": TrackerMemoryWriteNet(self.model).eval()}

    def modules(self):
        return {f"tracker:{self.variant}": self.model}
