"""Minimal vendored EfficientViT-SAM (inference only).

Source: https://github.com/mit-han-lab/efficientvit (Apache-2.0), see NOTICE.
"""

from .norm import set_norm_eps
from .sam import (
    EfficientViTSam,
    EfficientViTSamPredictor,
    efficientvit_sam_l0,
    efficientvit_sam_l1,
    efficientvit_sam_l2,
    efficientvit_sam_xl0,
    efficientvit_sam_xl1,
)

# name -> (builder, norm eps); mirrors efficientvit/sam_model_zoo.py.
REGISTERED_EFFICIENTVIT_SAM_MODEL = {
    "efficientvit-sam-l0": (efficientvit_sam_l0, 1e-6),
    "efficientvit-sam-l1": (efficientvit_sam_l1, 1e-6),
    "efficientvit-sam-l2": (efficientvit_sam_l2, 1e-6),
    "efficientvit-sam-xl0": (efficientvit_sam_xl0, 1e-6),
    "efficientvit-sam-xl1": (efficientvit_sam_xl1, 1e-6),
}


def create_efficientvit_sam_model(name, **kwargs):
    """Build an (untrained) EfficientViT-SAM; load weights separately.

    Unlike upstream, this never touches the filesystem; callers load the
    checkpoint themselves (with strict key checking).
    """
    if name not in REGISTERED_EFFICIENTVIT_SAM_MODEL:
        raise ValueError(
            f"Cannot find {name} in the model zoo. List of models: "
            f"{list(REGISTERED_EFFICIENTVIT_SAM_MODEL)}")
    model_cls, norm_eps = REGISTERED_EFFICIENTVIT_SAM_MODEL[name]
    model = model_cls(**kwargs)
    set_norm_eps(model, norm_eps)
    return model


__all__ = [
    "EfficientViTSam",
    "EfficientViTSamPredictor",
    "create_efficientvit_sam_model",
    "REGISTERED_EFFICIENTVIT_SAM_MODEL",
]
