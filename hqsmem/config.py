"""Configuration schema for the HQ-SMem pipeline.

Configs are plain JSON (or YAML) documents mirroring these dataclasses. Unknown
keys are rejected so that typos in sweep configs fail loudly instead of being
silently ignored.
"""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import json
import os


TRACKERS = ("deaott", "deaots", "deaotl", "swinb_deaotl")
SEGMENTERS = ("hq_sam_vit_h", "light_hq_sam", "efficientvit_sam_l0")
SKIPPED_FRAME_POLICIES = ("tracker_only", "iou_sam")
DINO_TRIGGERS = ("interval", "confidence")


@dataclass
class DINOConfig:
    # Sub-directory of ``<weights_dir>/dino`` holding a HuggingFace DINOv2 export.
    model: str = "dinov2-small"
    dimensions: int = 384
    longest_edge: int = 518
    patch_size: int = 14
    every_n_frames: int = 1
    # Gate (Eq. 9): accept the best refiner proposal only if its DINO
    # descriptor's cosine similarity to the tracker-mask descriptor reaches
    # this value.
    mask_similarity_threshold: float = 0.80


@dataclass
class MemoryConfig:
    policy: str = "smem"
    # Max K/V frames per object, *including* the protected reference frame.
    capacity: int = 10
    # rho in MuSMem Eq. 14: replace the removal candidate if Rel >= rho.
    similarity_threshold: float = 0.50
    # gamma in MuSMem Eq. 12: S = Rel * (1 - gamma * Fr).
    freshness_weight: float = 0.20
    # Fixed long-term memory write cadence in frames (online setting).
    long_term_interval: int = 30
    # DeAOT short-term memory skip (TEST_SHORT_TERM_MEM_GAP in the paper code).
    short_term_gap: int = 2


@dataclass
class SchedulerConfig:
    # What to do with refinement on frames where DINO is not run
    # (only relevant when dino.every_n_frames > 1).
    skipped_frame_policy: str = "tracker_only"
    iou_threshold: float = 0.59
    # When DINO (and, with tracker_only, the refiner) runs:
    #   "interval":   every dino.every_n_frames frames (frames 1, 1+n, 1+2n, ...).
    #   "confidence": when the tracker's confidence drops (min over objects of the mean
    #                 softmax probability inside the object's predicted mask, at the
    #                 decoder's 1/4 resolution, < confidence_threshold), when the set of
    #                 visible objects changes, on every long-term memory write, and at
    #                 least every dino.every_n_frames frames.
    dino_trigger: str = "interval"
    confidence_threshold: float = 0.85


@dataclass
class RefinerConfig:
    # 3 = SAM's three multimask proposals (each merged with the HQ token for
    # HQ-SAM variants); 1 = the refiner's single best proposal by predicted IoU.
    num_proposals: int = 3
    # Refiner image-encoder input (long side) override; 0 = the model's default.
    # Only EfficientViT-SAM supports it (its neck resamples to the 64x64 embedding grid).
    image_size: int = 0


@dataclass
class ModelConfig:
    tracker: str = "deaott"
    segmenter: str = "light_hq_sam"
    # Optional checkpoint overrides, relative to weights_dir (or absolute).
    # Empty string selects the canonical file for the chosen variant.
    tracker_checkpoint: str = ""
    segmenter_checkpoint: str = ""
    # TEST_MAX_LONG_EDGE of the paper code (800 * 1.3).
    tracker_longest_edge: int = 1040


@dataclass
class HQSMemConfig:
    name: str = ""
    teacher_forcing: bool = True
    enable_dino: bool = True
    enable_smem: bool = True
    dino: DINOConfig = field(default_factory=DINOConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    refiner: RefinerConfig = field(default_factory=RefinerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    _SECTIONS = {
        "dino": DINOConfig,
        "memory": MemoryConfig,
        "scheduler": SchedulerConfig,
        "refiner": RefinerConfig,
        "model": ModelConfig,
    }

    @classmethod
    def from_file(cls, path):
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".json":
            data = json.loads(path.read_text())
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError("PyYAML is required to load YAML configuration") from exc
            data = yaml.safe_load(path.read_text()) or {}
        else:
            raise ValueError(f"unsupported config file type: {path}")
        return cls.from_dict(data)

    @classmethod
    def from_any(cls, config):
        """Accept an HQSMemConfig, a dict, or a path to a JSON/YAML file."""
        if isinstance(config, HQSMemConfig):
            return config
        if isinstance(config, dict):
            return cls.from_dict(config)
        if isinstance(config, (str, os.PathLike)):
            return cls.from_file(config)
        raise TypeError(f"unsupported config type: {type(config).__name__}")

    @classmethod
    def from_dict(cls, data):
        data = dict(data or {})
        top_level = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - top_level)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        kwargs = {}
        for key, value in data.items():
            section = cls._SECTIONS.get(key)
            if section is None:
                kwargs[key] = value
                continue
            value = dict(value or {})
            allowed = {f.name for f in fields(section)}
            bad = sorted(set(value) - allowed)
            if bad:
                raise ValueError(f"unknown keys in config section '{key}': {bad}")
            kwargs[key] = section(**value)
        return cls(**kwargs)

    def to_dict(self):
        return asdict(self)

    def validate(self):
        if self.memory.policy != "smem":
            raise ValueError("memory.policy must be 'smem'")
        if self.memory.capacity < 1:
            raise ValueError("memory.capacity must be at least 1")
        if self.memory.long_term_interval < 1:
            raise ValueError("memory.long_term_interval must be at least 1")
        if self.memory.short_term_gap < 1:
            raise ValueError("memory.short_term_gap must be at least 1")
        if not 0.0 <= self.memory.freshness_weight <= 1.0:
            raise ValueError("memory.freshness_weight must be in [0, 1]")
        if self.dino.every_n_frames < 1:
            raise ValueError("dino.every_n_frames must be at least 1")
        if self.dino.longest_edge < self.dino.patch_size:
            raise ValueError("dino.longest_edge must be at least one patch")
        if self.scheduler.skipped_frame_policy not in SKIPPED_FRAME_POLICIES:
            raise ValueError("unsupported skipped-frame policy")
        if self.refiner.num_proposals not in (1, 3):
            raise ValueError("refiner.num_proposals must be 1 or 3")
        if self.refiner.image_size < 0 or (self.refiner.image_size and self.refiner.image_size % 32):
            raise ValueError("refiner.image_size must be 0 or a positive multiple of 32")
        if self.refiner.image_size and not self.model.segmenter.startswith("efficientvit"):
            raise ValueError("refiner.image_size is only supported for EfficientViT-SAM")
        if self.scheduler.dino_trigger not in DINO_TRIGGERS:
            raise ValueError("scheduler.dino_trigger must be one of: " + ", ".join(DINO_TRIGGERS))
        if not 0.0 < self.scheduler.confidence_threshold <= 1.0:
            raise ValueError("scheduler.confidence_threshold must be in (0, 1]")
        if self.enable_smem and not self.enable_dino:
            raise ValueError("enable_smem requires enable_dino descriptors")
        if self.model.tracker not in TRACKERS:
            raise ValueError("model.tracker must be one of: " + ", ".join(TRACKERS))
        if self.model.segmenter not in SEGMENTERS:
            raise ValueError("model.segmenter must be one of: " + ", ".join(SEGMENTERS))
        if self.model.tracker_longest_edge < 16:
            raise ValueError("model.tracker_longest_edge is too small")
        return self
