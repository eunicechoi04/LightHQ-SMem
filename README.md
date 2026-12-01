# HQSMem

Workspace containing the tracking and segmentation codebases for HQSMem:
- `DMAOT-VOTS2023/` — Decoupled Memory AOT tracker (`DMAOT-VOTS2023/readme.md`)
- `dqasot/` — DQA-SOT / HQ-SAM integration scripts and configs
- `segment-anything-2-real-time/` — Real-time SAM 2 integration and notebooks

Large model weights (`.pth`, `.pt`) and rendered videos (`.mp4`) are excluded from Git.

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
