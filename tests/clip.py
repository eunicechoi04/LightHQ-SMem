"""Tiny test clip from the DMAOT demo sequence (frame-0 masks only)."""

import os

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEMO_DIR = os.path.join(REPO_ROOT, "DMAOT-VOTS2023", "dmaot", "datasets", "Demo")
SEQUENCE = "1001_3iEIq5HBY1s"
# Demo ids kept (a signboard and two overlapping people), relabelled 1..3.
KEEP_IDS = (5, 11, 10)
DEFAULT_WEIGHTS_DIR = "/workspace/staging/weights"


def weights_dir():
    return os.environ.get("HQSMEM_WEIGHTS_DIR", DEFAULT_WEIGHTS_DIR)


def load_clip(num_frames=8, width=640, sequence=SEQUENCE, keep_ids=KEEP_IDS):
    """Returns (frames: list of HxWx3 uint8 RGB, labels0: HxW uint8)."""
    image_dir = os.path.join(DEMO_DIR, "images", sequence)
    mask_dir = os.path.join(DEMO_DIR, "masks", sequence)
    names = sorted(os.listdir(image_dir))[:num_frames]
    frames = []
    for name in names:
        image = np.array(Image.open(os.path.join(image_dir, name)).convert("RGB"))
        height = int(round(image.shape[0] * width / image.shape[1]))
        frames.append(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))
    mask = np.array(Image.open(os.path.join(mask_dir, sorted(os.listdir(mask_dir))[0])))
    mask = cv2.resize(mask, (frames[0].shape[1], frames[0].shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    labels = np.zeros(mask.shape, dtype=np.uint8)
    for new_id, old_id in enumerate(keep_ids, start=1):
        labels[mask == old_id] = new_id
    return frames, labels
