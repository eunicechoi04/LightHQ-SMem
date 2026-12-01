#!/usr/bin/env bash
# LightHQ-SMem evaluator entrypoint. Final JSON on stdout; everything else on stderr.
set -euo pipefail
cd "$(dirname "$0")"
exec python evaluate.py "$@"
