# HQSMem

Workspace containing the tracking and segmentation codebases for HQSMem:
- `DMAOT-VOTS2023/` — Decoupled Memory AOT tracker (`DMAOT-VOTS2023/readme.md`)
- `dqasot/` — DQA-SOT / HQ-SAM integration scripts and configs
- `segment-anything-2-real-time/` — Real-time SAM 2 integration and notebooks
- `hqsmem/` — LightHQ-SMem pipeline package (`hqsmem/README.md`)
- `configs/` — JSON pipeline presets (tracker × refiner combinations)
- `third_party/efficientvit_sam/` — Vendored inference-only EfficientViT-SAM (Apache-2.0)
- `tools/`, `tests/` — CPU benchmark, Core ML export script, and test suite

Large model weights (`.pth`, `.pt`) and rendered videos (`.mp4`) are excluded from Git.

## Updates: LightHQ-SMem pipeline

This update adds `hqsmem/`, a self-contained, exportable implementation of the HQ-SMem
tracking pipeline. It combines a DeAOT tracker, a SAM-family box refiner, a DINOv2-S proposal
gate, SMem smart memory, and teacher-forced memory feedback. Full design notes are in
[`hqsmem/README.md`](hqsmem/README.md). The iOS / Core ML porting guide is in
[`PORTING_IOS.md`](PORTING_IOS.md), and weight sources and checksums are in [`WEIGHTS.md`](WEIGHTS.md).

### What's new

- **`hqsmem/` package** with a small API (`build_pipeline` → `Pipeline.start` / `step` /
  `diagnostics` / `model_inventory`). Each step processes one frame online. Runs are
  deterministic, and CPU and CUDA use the same code path.
  ```python
  from hqsmem.api import build_pipeline
  pipe = build_pipeline("configs/deaott__light_hq_sam.json", weights_dir="weights", device="cpu")
  pipe.start(first_frame_rgb, first_frame_labels)
  labels = pipe.step(next_frame_rgb)
  ```
- **Swappable models via `configs/`.** The tracker can be `deaott` / `deaots` / `deaotl` /
  `swinb_deaotl`, and the refiner can be `light_hq_sam` / `efficientvit_sam_l0` / `hq_sam_vit_h`.
  There are DINOv3 variants too. `reference.json` is the heavy quality reference, and
  `submission.json` is a copy of `deaotl__light_hq_sam.json`. The schema is strict, so unknown
  keys are rejected.
- **SMem smart memory.** The long-term memory update follows the simplified MuSMem rule: every 30
  frames it scores relevance × freshness, then replaces, appends or evicts entries. Each object
  (and the background) can hold up to 10 frames, including the protected first-frame entry. The
  same decision is then applied to the tracker's per-object K/V memory.
- **Core ML export.** All five per-frame networks (`tracker_step`, `tracker_memory_write`,
  `refiner_image_encoder`, `refiner_prompt_decoder`, `dino`) convert to fp16 mlprogram for iOS 17.
  Use `tools/export_coreml.py` to convert them. Ops that Core ML lacks were rewritten exactly in
  PyTorch, e.g. bicubic resize as constant matmuls in `hqsmem/interp.py`.
- **Vendored EfficientViT-SAM-L0** in `third_party/efficientvit_sam/`, an inference-only subset
  of mit-han-lab/efficientvit.
- **Tools and tests.** `tools/benchmark_cpu.py` gives per-stage CPU timing. `tests/` covers the
  API contract, determinism, SMem/K-V alignment, refiner equivalence, export fidelity, and the
  exactness of the attention and resize rewrites.

### Changes to `DMAOT-VOTS2023/dmaot`

- **`engines/dm_aot_engine.py`, `dm_deaot_engine.py`**: the memory-update methods accept an
  optional `memory_decisions` dict from SMem and apply it per object. The engine also keeps a
  parallel list of entry ids, with the reference frame protected. The legacy fixed-gap +
  `drop_memories` path is unchanged when no decisions are passed. This also fixes an upstream bug
  in `drop_memories`: when no entry could be dropped (`droped_idx == -1`), the memory list was
  rebuilt with duplicated entries.
- **`layers/attention.py`**: `MultiheadLocalAttentionV2/V3` and `LocalGatedPropagation` use an
  exact dense formulation of local window attention, so the CUDA correlation extension is no
  longer needed. This replaces a path that took about 11 s/frame on CPU and needed about
  2.2 GB/layer at 720p. `LocalGatedPropagation` also no longer caches `qk_mask` on the module,
  which keeps export-coverage checks clean.
- **`layers/transformer.py`**: `enable_corr` now defaults to `False`. Results no longer depend on
  whether the CUDA extension is installed, and building a model no longer prints an import
  failure to stdout. Pass `enable_corr=True` to opt back in.

### Running the tests

```bash
OMP_NUM_THREADS=4 python -m pytest -q tests   # CPU, ~10 min
```

Dependencies: Python 3.11, PyTorch 2.7.1, numpy < 2, opencv-python-headless 4.10, timm 0.9.16,
segment-anything-hq 0.3, transformers >= 4.44, safetensors, coremltools 9.0.

## Setup Checkpoints

Run `setup_checkpoints.py` from the repository root to download and automatically place all checkpoints into their required folders (`dqasot/`, `dqasot/pretrain_models/`, `DMAOT-VOTS2023/pretrained_models/`, and `segment-anything-2-real-time/checkpoints/`)—no manual moving needed.

```bash
# 1. Check which checkpoints are missing or already installed
python setup_checkpoints.py --status

# 2. Download and auto-place all checkpoints from the configured bundle URL
python setup_checkpoints.py
```

### Other options

```bash
# Download from a specific zip URL (direct HTTPS, Hugging Face, Dropbox, or Google Drive*)
python setup_checkpoints.py --url <ZIP_URL>

# If you already downloaded the zip manually, extract and place everything automatically
python setup_checkpoints.py --zip /path/to/hqsmem_checkpoints.zip

# If the bundle omits SAM 2 weights, fetch them directly from Meta's official CDN
python setup_checkpoints.py --sam2-official
```

*\*For Google Drive links, install `gdown` first (`pip install gdown`).*

## Maintainer Note (Packaging Checkpoints)

To bundle the local weights into a zip and configure the default download URL in `checkpoints_manifest.json`:

```bash
# Full bundle (~10.2 GiB)
python scripts/package_checkpoints.py

# Smaller bundle (~5.9 GiB: deduplicates shared weights and skips SAM 2 weights)
python scripts/package_checkpoints.py --exclude-sam2 --dedupe
```

Upload the generated zip (`dist_checkpoints/hqsmem_checkpoints.zip`) to Google Drive, Hugging Face, or another file host, then add its URL to `"bundle_urls"` in `checkpoints_manifest.json` before pushing.
