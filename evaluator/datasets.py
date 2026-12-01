"""Loader for the unified VOS layout used by the data sources.

<root>/<dataset>/JPEGImages/<seq>/<frame>.jpg
<root>/<dataset>/Annotations/<seq>/<frame>.png   (indexed PNG, value = object id)
<root>/<dataset>/Ignore/<seq>/<frame>.png        (votst only; 255 = ignore)
<root>/<dataset>/meta.json
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_ROOTS = {
    "public": os.path.join(HERE, "..", "data-public"),
    "heldout": os.path.join(HERE, "..", "data-heldout"),
}


@dataclass
class Sequence:
    split: str
    dataset: str
    name: str
    root: str
    frames: list
    annotated: set
    objects: list
    height: int
    width: int
    meta: dict = field(default_factory=dict)

    @property
    def key(self):
        return f"{self.split}/{self.dataset}/{self.name}"

    def image_path(self, frame):
        return os.path.join(self.root, self.dataset, "JPEGImages", self.name, frame + ".jpg")

    def ann_path(self, frame):
        return os.path.join(self.root, self.dataset, "Annotations", self.name, frame + ".png")

    def ignore_path(self, frame):
        return os.path.join(self.root, self.dataset, "Ignore", self.name, frame + ".png")

    def load_image(self, frame):
        img = cv2.imread(self.image_path(frame), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.image_path(frame))
        return np.ascontiguousarray(img[:, :, ::-1])  # RGB

    def load_labels(self, frame):
        return np.array(Image.open(self.ann_path(frame)), dtype=np.uint8)

    def load_ignore(self, frame):
        p = self.ignore_path(frame)
        if not os.path.exists(p):
            return None
        ign = np.array(Image.open(p))
        return ign > 127 if ign.any() else None

    def truncated(self, max_frames):
        if not max_frames or len(self.frames) <= max_frames:
            return self
        frames = self.frames[:max_frames]
        return Sequence(self.split, self.dataset, self.name, self.root, frames,
                        {f for f in self.annotated if f in set(frames)}, self.objects,
                        self.height, self.width, self.meta)


def _strip_ext(name):
    return os.path.splitext(name)[0]


def load_split(split, datasets=None):
    root = os.path.normpath(SPLIT_ROOTS[split])
    seqs = []
    if not os.path.isdir(root):
        raise FileNotFoundError(f"data split '{split}' not found at {root}")
    for dataset in sorted(os.listdir(root)):
        meta_path = os.path.join(root, dataset, "meta.json")
        if not os.path.isfile(meta_path) or (datasets and dataset not in datasets):
            continue
        meta = json.load(open(meta_path))
        entries = meta.get("sequences", meta)
        for name in sorted(entries):
            m = entries[name]
            frames = [_strip_ext(f) for f in m["frames"]]
            annotated = {_strip_ext(f) for f in m["annotated_frames"]}
            if m.get("evaluation_frames"):
                # VOTSt: VOTS analyses score only frames tagged "evaluation" (filter_tag).
                annotated &= {_strip_ext(f) for f in m["evaluation_frames"]}
            seqs.append(Sequence(split, dataset, name, root, frames, annotated,
                                 [int(o) for o in m["objects"]], int(m["height"]),
                                 int(m["width"]), m))
    return seqs


class FrameReader:
    """Decode frames ahead of the consumer on a small thread pool (cv2 releases the GIL)."""

    def __init__(self, seq, lookahead=8, workers=3):
        self.seq = seq
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.lookahead = lookahead

    def __iter__(self):
        frames = self.seq.frames
        futures = {}
        for i in range(min(self.lookahead, len(frames))):
            futures[i] = self.pool.submit(self.seq.load_image, frames[i])
        for i, f in enumerate(frames):
            img = futures.pop(i).result()
            nxt = i + self.lookahead
            if nxt < len(frames):
                futures[nxt] = self.pool.submit(self.seq.load_image, frames[nxt])
            yield i, f, img
        self.pool.shutdown(wait=False)
