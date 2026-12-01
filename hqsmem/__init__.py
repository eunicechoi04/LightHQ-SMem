"""HQ-SMem: DeAOT tracker + SAM-family refiner + DINOv2 gate + smart memory.

Importing the package puts the vendored DMAOT code and ``third_party`` on
``sys.path`` (see ``_paths.py``). The light-weight, framework-neutral pieces
are re-exported here; the evaluator entry point is ``hqsmem.api``.
"""

from . import _paths  # noqa: F401
from .config import HQSMemConfig
from .memory import MemoryBank, MemoryEntry, SmartMemory
from .scheduler import FrameScheduler
from .selection import mask_iou, resolve_overlaps, select_candidate

__all__ = [
    "HQSMemConfig",
    "MemoryBank",
    "MemoryEntry",
    "SmartMemory",
    "FrameScheduler",
    "mask_iou",
    "resolve_overlaps",
    "select_candidate",
]
