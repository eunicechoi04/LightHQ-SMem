"""Networks run per frame, as exportable ``nn.Module``s (evaluator contract).

    export_networks(pipeline) -> [(name, module, example_inputs_tuple), ...]

Every module shares the live pipeline's ``nn.Parameter`` objects (no
copies); outputs are tensors or tuples of tensors. Example inputs are CPU
tensors with the shapes the pipeline uses for a 1280x720 frame, with
realistic values (derived from a real demo frame when the repository's
DMAOT demo images are present, else a synthetic frame):

  tracker_step           encoder + LSTT + FPN decoder for one frame, with a
                         FULL long-term memory (``memory.capacity`` frames of
                         the whole feature grid) and one short-term frame as
                         fixed-size inputs (``hqsmem.tracker.TrackerStepNet``)
  tracker_memory_write   ID embedding of the committed mask fused into the
                         frame's K/V (``TrackerMemoryWriteNet``)
  refiner_image_encoder  refiner image encoder (HQ-SAM: + image-only HQ branch)
  refiner_prompt_decoder box prompt encoder + mask decoder, batched over objects
  dino                   DINOv2 patch tokens

Calling this does not touch the pipeline's per-sequence state (no start()).
"""

import os

import cv2
import numpy as np
import torch

from .tracker import tracker_input_size

EXPORT_FRAME_SIZE = (720, 1280)  # (H, W)
EXPORT_NUM_OBJECTS = 3

_DEMO_SEQUENCE = ("DMAOT-VOTS2023", "dmaot", "datasets", "Demo")


def _demo_frame(frame_size, num_objects):
    """(rgb uint8 HxWx3, labels uint8 HxW with ids 1..num_objects)."""
    from . import _paths

    height, width = frame_size
    root = os.path.join(_paths.REPO_ROOT, *_DEMO_SEQUENCE)
    sequence = "1001_3iEIq5HBY1s"
    image_dir = os.path.join(root, "images", sequence)
    mask_dir = os.path.join(root, "masks", sequence)
    try:
        from PIL import Image

        image = np.array(Image.open(os.path.join(image_dir, sorted(os.listdir(image_dir))[0]))
                         .convert("RGB"))
        mask = np.array(Image.open(os.path.join(mask_dir, sorted(os.listdir(mask_dir))[0])))
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        labels = np.zeros((height, width), dtype=np.uint8)
        for new_id, old_id in enumerate((5, 11, 10)[:num_objects], start=1):
            labels[mask == old_id] = new_id
        if labels.max() == num_objects:
            return image, labels
    except (OSError, IndexError, ValueError):
        pass
    # Synthetic fallback: smooth colour field with elliptic objects.
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.stack([128 + 100 * np.sin(xx / 97 + c) * np.cos(yy / 61 - c) for c in range(3)], -1)
    image = np.clip(image + rng.normal(0, 8, image.shape), 0, 255).astype(np.uint8)
    labels = np.zeros((height, width), dtype=np.uint8)
    for k in range(num_objects):
        cy, cx = height * (0.3 + 0.2 * k), width * (0.25 + 0.25 * k)
        inside = ((yy - cy) / (0.12 * height)) ** 2 + ((xx - cx) / (0.08 * width)) ** 2 <= 1
        labels[inside] = k + 1
    return image, labels


def _plain(tensor):
    """Detached CPU copy that is a normal tensor (not an inference-mode
    tensor, which torch.jit.trace would reject)."""
    return tensor.detach().to("cpu").clone().contiguous()


def _tight_boxes(labels, num_objects):
    boxes = []
    for k in range(1, num_objects + 1):
        ys, xs = np.nonzero(labels == k)
        boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
    return np.asarray(boxes, dtype=np.float32)


@torch.no_grad()
def _tracker_examples(tracker, image, labels, capacity):
    """Example inputs for TrackerStepNet / TrackerMemoryWriteNet: memories of
    the given frame encoded as a reference frame (like DMAOT's
    add_reference_frame), the long-term memory tiled to ``capacity`` frames."""
    from utils.image import one_hot_mask

    aot = tracker.model
    height, width = image.shape[:2]
    new_h, new_w = tracker_input_size(height, width, tracker.longest_edge, tracker.align_corners)
    x = _plain(tracker.preprocess(image))
    mask = torch.from_numpy(labels.astype(np.float32))[None, None]
    mask = torch.nn.functional.interpolate(mask, size=(new_h, new_w), mode="nearest")
    one_hot = one_hot_mask(mask, aot.max_obj_num)
    device = next(aot.parameters()).device
    enc_embs = aot.encode_image(x.to(device))
    _, c, h, w = enc_embs[-1].shape
    id_emb = aot.get_id_emb(one_hot.to(device)).view(1, -1, h * w).permute(2, 0, 1)
    _, curr, long_term, short_term = aot.LSTT_forward(
        enc_embs, None, None, id_emb, pos_emb=None, size_2d=(h, w))
    memories = []
    for (lk, lv, _, lid), (sk, sv, _, sid) in zip(long_term, short_term):
        memories.extend([lk.repeat(capacity, 1, 1), lv.repeat(capacity, 1, 1),
                         lid.repeat(capacity, 1, 1), sk, sv, sid])
    step_example = (x,) + tuple(_plain(m) for m in memories)
    write_example = (_plain(one_hot),) + tuple(_plain(m[3]) for m in curr[1:])
    return step_example, write_example


def export_networks(pipeline, frame_size=EXPORT_FRAME_SIZE, num_objects=EXPORT_NUM_OBJECTS):
    """See module docstring. ``frame_size``/``num_objects`` only exist so
    tests can use smaller shapes; the evaluator uses the defaults."""
    image, labels = _demo_frame(frame_size, num_objects)
    capacity = pipeline.config.memory.capacity
    tracker_nets = pipeline.tracker.networks()
    step_example, write_example = _tracker_examples(pipeline.tracker, image, labels, capacity)
    networks = [
        ("tracker_step", tracker_nets["step"], step_example),
        ("tracker_memory_write", tracker_nets["memory_write"], write_example),
    ]
    refiner = pipeline.refiner
    if refiner is not None:
        with torch.no_grad():
            x, _ = refiner.preprocess(image)
            x = _plain(x)
            features = refiner.encoder_net(x.to(refiner.device))
            if not isinstance(features, tuple):
                features = (features,)
            boxes = refiner.transform.apply_boxes(_tight_boxes(labels, num_objects), labels.shape)
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        networks.append(("refiner_image_encoder", refiner.encoder_net, (x,)))
        networks.append(("refiner_prompt_decoder", refiner.decoder_net,
                         tuple(_plain(f) for f in features) + (boxes,)))
    appearance = pipeline.appearance
    if appearance is not None:
        with torch.no_grad():
            pixels = _plain(appearance.preprocess(image))
        networks.append(("dino", appearance.net, (pixels,)))
    return networks
