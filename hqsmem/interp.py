"""Bicubic resizing as matmuls with constant matrices.

``upsample_bicubic2d`` has no Core ML (coremltools 9) conversion. Bicubic
interpolation is linear and separable, so along each axis it is a constant
(out, in) matrix that depends only on the sizes:

    F.interpolate(x, size=(H, W), mode="bicubic", align_corners=False)
        == M_h @ x @ M_w^T                      (up to float rounding)

Used for DINOv2's position-embedding resize and EfficientViT-SAM's neck.
"""

import functools
import math

import numpy as np
import torch


@functools.lru_cache(maxsize=64)
def _bicubic_matrix(in_size, out_size, a):
    def near(t):  # |t| <= 1
        return ((a + 2) * t - (a + 3)) * t * t + 1

    def far(t):  # 1 < |t| < 2
        return ((a * t - 5 * a) * t + 8 * a) * t - 4 * a

    scale = in_size / out_size
    matrix = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        real = scale * (i + 0.5) - 0.5
        base = math.floor(real)
        t = real - base
        for tap, weight in enumerate((far(t + 1), near(t), near(1 - t), far(2 - t))):
            matrix[i, min(max(base - 1 + tap, 0), in_size - 1)] += weight
    matrix.setflags(write=False)
    return matrix


def bicubic_matrix(in_size, out_size, a=-0.75):
    """(out_size, in_size) matrix of PyTorch's bicubic kernel (a = -0.75,
    half-pixel centres, border-clamped taps, scale = in/out)."""
    return _bicubic_matrix(int(in_size), int(out_size), float(a))


def bicubic_resize(x, size):
    """``F.interpolate(x, size, mode="bicubic", align_corners=False)`` for an
    (..., H, W) tensor, as two matmuls."""
    in_h, in_w = int(x.shape[-2]), int(x.shape[-1])
    out_h, out_w = int(size[0]), int(size[1])
    rows = torch.tensor(bicubic_matrix(in_h, out_h), dtype=x.dtype, device=x.device)
    cols = torch.tensor(bicubic_matrix(in_w, out_w), dtype=x.dtype, device=x.device)
    return torch.matmul(rows, torch.matmul(x, cols.t()))
