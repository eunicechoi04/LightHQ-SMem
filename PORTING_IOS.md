# LightHQ-SMem: porting guide for an iOS / Core ML app

This is the reference PyTorch implementation of the LightHQ-SMem pipeline (HQ-SMem-style
tracking with SMem smart memory) with swappable trackers and refiners. Everything an app needs to
reproduce is in `hqsmem/` (pipeline logic), `DMAOT-VOTS2023/dmaot/` (the DeAOT tracker networks),
`third_party/efficientvit_sam/` (EfficientViT-SAM networks) and `configs/` (presets).
`hqsmem/README.md` has the full design notes; this file is the short version for the port.

## 1. What runs per frame

Input: one RGB frame. State: the tracker's memory, SMem banks, frame counter.
Output: one label map (0 = background, 1..N = objects) at the frame's resolution.

| # | Step | Kind | Core ML network (from `hqsmem/export_probe.py`) |
|---|---|---|---|
| 1 | Resize frame (long edge <= 1040, sides snapped to 16k+1 for MobileNet DeAOTs), normalise | glue | |
| 2 | Tracker propagation: encoder + LSTT attention over long-term + short-term memory + decoder -> per-object logits | network | `tracker_step` |
| 3 | Upsample logits to frame size, argmax -> coarse label map | glue | |
| 4 | DINO: resize frame (long edge 518, multiples of 14), patch-token feature map | network | `dino` |
| 5 | Refiner image encoder on the frame (1024x1024 for HQ-SAM / Light HQ-SAM, 512x512 for EfficientViT-SAM) | network | `refiner_image_encoder` |
| 6 | For every object: tight box of its coarse mask; all boxes in one batch -> 3 proposal masks each | network | `refiner_prompt_decoder` |
| 7 | Gate: mask-pooled DINO descriptor of each proposal vs the coarse mask; take the most similar proposal; accept only if cosine similarity > 0.80, else keep the coarse mask | glue | |
| 8 | Overlap resolution between objects (vectorised: single claimant wins; contested pixel -> tracker owner, else highest tracker probability) | glue | |
| 9 | **Output** = resolved label map | | |
| 10 | Teacher forcing: encode the resolved map as identity embeddings and store it as short-term memory (every frame) | network | `tracker_memory_write` |
| 11 | Every 30 frames: SMem long-term update per object (and background): relevance x freshness score, replace / append / evict, then apply the same decision to that object's K/V memory | glue | |

"glue" = plain array logic to reimplement in Swift (Accelerate / Metal / vImage). It is small:
`hqsmem/selection.py` (boxes, gate, overlap resolution), `hqsmem/memory.py` + `hqsmem/kv.py`
(SMem), `hqsmem/appearance.py::pool` (mask-weighted mean of DINO tokens), `hqsmem/scheduler.py`.

## 2. SMem rule (step 11), exactly as implemented

Per object bank, capacity 10 entries including the protected first-frame entry. For a new
descriptor z_t (mask-pooled DINO feature of the committed mask, L2-normalised) at frame t:

- for each non-protected entry j: Rel_j = cos(z_j, z_t), Fr_j = 1 / (t - t_j),
  S_j = Rel_j * (1 - 0.2 * Fr_j)
- candidate c = argmax_j S_j
- if Rel_c >= 0.5: replace entry c with the new frame (same slot)
- else: append the new frame; if the bank is full, first evict c
- apply the same action to the object's tracker K/V memory slot list

## 3. Converting the networks

```
python tools/export_coreml.py --config configs/submission.json --network tracker_step
python tools/export_coreml.py --config configs/submission.json --coverage
```

Recipe (what the project's evaluator checks on every run): `torch.jit.trace` then
`coremltools.convert(convert_to="mlprogram", compute_precision=FLOAT16,
minimum_deployment_target=iOS17)`. All five networks convert for DeAOT-T/L + Light HQ-SAM and
DeAOT-T + EfficientViT-SAM-L0. Ops Core ML lacks were rewritten exactly in PyTorch (bicubic resize as
constant matmuls, DeAOT local attention without the CUDA correlation op).


### Verified conversions (fp16 mlprogram, iOS17 target, 1280x720 frame, 3 objects, full 10-frame memory)

| config | tracker_step | tracker_memory_write | refiner_image_encoder | refiner_prompt_decoder | dino |
|---|---|---|---|---|---|
| deaott + light_hq_sam | ok, 35.0 MB | ok, 1.9 MB | ok, 14.7 MB | ok, 21.2 MB | ok, 43.8 MB |
| deaott + efficientvit_sam_l0 | ok, 35.0 MB | ok, 1.9 MB | ok, 61.6 MB | ok, 20.8 MB | (same DINOv2) |
| deaotl + light_hq_sam | ok, 45.9 MB | ok, 3.0 MB | ok, 14.7 MB | ok, 21.2 MB | (same DINOv2) |

Package sizes include constants baked in at the fixed export shapes (e.g. resize matrices,
attention index tables), so they exceed 2 bytes x parameters. DINOv3 ViT-S/16 (optional encoder)
also converts with this recipe.

## 4. Known porting issues to plan for

- **Variable-length tracker memory.** In PyTorch the long-term memory is a concatenation of
  per-object patch subsets (DMAOT stores only the patches each object covers), so its length T
  changes from frame to frame. The exported `tracker_step` uses a fixed T (a full 10-frame
  memory). On device, either pad memory to a fixed T and add an attention mask, or export with
  Core ML flexible / enumerated shapes. The padding approach changes the network slightly (masked
  softmax) and should be checked against the PyTorch outputs.
- **Short-term memory** is the frame from 2 steps back (`short_term_gap = 2`).
- **Multiple objects**: DeAOT handles up to 10 objects per engine; more objects create extra
  engines (see `DMAOT-VOTS2023/dmaot/networks/engines/dm_aot_engine.py`).
- **Precision**: quality is measured in fp32 PyTorch; the phone runs fp16. Compare a few
  sequences' masks between the Core ML and PyTorch versions.
- Tensor layouts are PyTorch NCHW; see the input/output shapes in `export_probe.py` and the
  docstrings of `TrackerStepNet` / `TrackerMemoryWriteNet` in `hqsmem/tracker.py`.

## 5. Swapping models and speed settings

Configs are JSON (`configs/`), strict schema. The swap points are:
- `model.tracker`: `deaott` | `deaots` | `deaotl` | `swinb_deaotl`
- `model.segmenter`: `light_hq_sam` | `efficientvit_sam_l0` | `hq_sam_vit_h`
- `dino.model`: `dinov2-small` (ViT-S/14) | `dinov3-vits16` (ViT-S/16; gated weights)
- `refiner.num_proposals`: 3 (1 is supported)
- `dino.mask_similarity_threshold` (gate; the variant sweep found 0.95-0.98 better than 0.80)
- `memory.*` (SMem: capacity, replace threshold `similarity_threshold`, freshness weight, write interval)

Speed settings (resolution and how often DINO / the refiner run):
- `model.tracker_longest_edge` (default 1040): tracker input long side. Below ~800 small objects
  start to get lost in our tests.
- `dino.longest_edge` (default 518; 336 measured equal quality at ~40% of DINO's cost).
- `refiner.image_size` (default 0 = 512 for EfficientViT-SAM): EfficientViT-SAM encoder input; its
  neck resamples to the 64x64 embedding grid, so e.g. 384 works. Not supported for HQ-SAM.
- `dino.every_n_frames` + `scheduler.dino_trigger` decide on which frames DINO runs:
  - `"interval"`: frames 0, 1, 1+n, 1+2n, ... (n = every_n_frames).
  - `"confidence"`: DINO runs when the tracker's confidence drops
    (min over objects of the mean softmax probability of the object inside its own predicted mask,
    on a 4x-subsampled logit grid, `< scheduler.confidence_threshold`), when the set of visible
    objects changes, on every SMem write frame (every `memory.long_term_interval` frames), and at
    least every `dino.every_n_frames` frames. Logic: `hqsmem/scheduler.py::confidence_dino_due`;
    confidence: `hqsmem/tracker.py::DeAOTTracker._confidence`.
- `scheduler.skipped_frame_policy` (frames where DINO does not run):
  - `"tracker_only"`: no refinement on those frames (refiner runs only with DINO).
  - `"iou_sam"`: the refiner still runs; the proposal with the best IoU against the tracker mask is
    accepted if IoU > `scheduler.iou_threshold`.
- Long-term memory writes need a DINO descriptor: in interval mode a due write waits for the next
  DINO frame; in confidence mode a write frame always runs DINO.

For the Swift port, the scheduler and confidence are plain logic (no networks): the confidence needs
the tracker's per-object logits, which `tracker_step` already outputs.

## 6. Running it in Python

```python
from hqsmem.api import build_pipeline
pipe = build_pipeline("configs/deaott__light_hq_sam.json", weights_dir="weights", device="cpu")
pipe.start(first_frame_rgb, first_frame_labels)    # uint8 HxWx3, uint8 HxW (0..N)
for frame in frames[1:]:
    labels = pipe.step(frame)                       # uint8 HxW
```

Dependencies: Python 3.11, PyTorch 2.7.1, numpy < 2, opencv-python-headless 4.10, timm 0.9.16,
segment-anything-hq 0.3, transformers >= 4.44, safetensors, coremltools 9.0. Weights: see
`WEIGHTS.md` (sources and SHA-256).
