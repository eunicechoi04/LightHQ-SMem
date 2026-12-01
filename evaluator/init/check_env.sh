#!/usr/bin/env bash
# Fails the run early if the evaluator environment is incomplete.
set -euo pipefail
python - <<'PY'
import torch, numpy, cv2, PIL, coremltools, transformers, timm, segment_anything_hq  # noqa: F401
assert numpy.__version__.startswith("1."), numpy.__version__
print("env ok: torch", torch.__version__, "cuda", torch.cuda.is_available(), "coremltools", coremltools.__version__)
PY
