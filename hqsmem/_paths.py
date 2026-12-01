"""Import-path setup for the vendored DMAOT code and third-party models.

The DMAOT fork under ``DMAOT-VOTS2023/dmaot`` uses absolute imports such as
``from networks.layers.basic import ...`` and ``configs.models.<name>``, so its
directory has to be on ``sys.path``. Everything is resolved relative to this
file so the package works regardless of the caller's working directory.
"""

import os
import sys

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(PACKAGE_DIR)
DMAOT_ROOT = os.path.join(REPO_ROOT, "DMAOT-VOTS2023")
DMAOT_PACKAGE = os.path.join(DMAOT_ROOT, "dmaot")
THIRD_PARTY = os.path.join(REPO_ROOT, "third_party")
CONFIG_DIR = os.path.join(REPO_ROOT, "configs")

# Highest priority first. DMAOT's package dir must precede everything else so
# that its generic top-level names (networks, utils, configs, dataloaders)
# resolve to the fork. The repository root itself is deliberately NOT added:
# ``hqsmem`` is already importable when this runs, and adding the root would
# merge the JSON preset directory ``configs/`` into DMAOT's ``configs``
# namespace package.
_SEARCH_PATHS = (DMAOT_PACKAGE, DMAOT_ROOT, THIRD_PARTY)


def ensure_paths():
    for path in reversed(_SEARCH_PATHS):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


ensure_paths()
