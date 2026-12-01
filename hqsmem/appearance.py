"""DINO appearance encoder (DINOv2 or DINOv3 ViT): one forward per frame, masked
average pooling of patch tokens per mask (phi(x, y) in HQ-SMem Eq. 8)."""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .interp import bicubic_matrix

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _MatmulBicubicPositionEmbeddings:
    """Mixin for ``transformers`` ``Dinov2Embeddings``: the same bicubic
    resize of the position-embedding grid as the original
    ``interpolate_pos_encoding``, written as two matmuls with constant
    (shape-only) matrices. ``upsample_bicubic2d`` has no Core ML conversion;
    the result is equal up to float rounding."""

    def interpolate_pos_encoding(self, embeddings, height, width):
        # Python ints throughout: under torch.jit.trace sizes may be traced
        # tensors; the export uses fixed shapes, so they become constants.
        num_patches = int(embeddings.shape[1]) - 1
        num_positions = int(self.position_embeddings.shape[1]) - 1
        if not torch.jit.is_tracing() and num_patches == num_positions and height == width:
            return self.position_embeddings
        class_pos_embed = self.position_embeddings[:, :1]
        patch_pos_embed = self.position_embeddings[:, 1:]
        dim = int(embeddings.shape[-1])
        new_h, new_w = int(height) // self.patch_size, int(width) // self.patch_size
        side = math.isqrt(num_positions)
        target_dtype = patch_pos_embed.dtype
        device = patch_pos_embed.device
        rows = torch.tensor(bicubic_matrix(side, new_h), dtype=torch.float32, device=device)
        cols = torch.tensor(bicubic_matrix(side, new_w), dtype=torch.float32, device=device)
        grid = patch_pos_embed.to(torch.float32).reshape(side, side * dim)
        grid = torch.matmul(rows, grid).reshape(new_h, side, dim)              # rows resized
        grid = grid.permute(1, 0, 2).reshape(side, new_h * dim)
        grid = torch.matmul(cols, grid).reshape(new_w, new_h, dim)             # cols resized
        patch_pos_embed = grid.permute(1, 0, 2).reshape(1, new_h * new_w, dim).to(target_dtype)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)


def make_position_interpolation_exportable(model):
    embeddings = model.embeddings
    if not isinstance(embeddings, _MatmulBicubicPositionEmbeddings):
        cls = type(embeddings)
        embeddings.__class__ = type("Exportable" + cls.__name__,
                                    (_MatmulBicubicPositionEmbeddings, cls), {})
    return model


SUPPORTED_MODEL_TYPES = ("dinov2", "dinov3_vit")


class DinoPatchTokens(nn.Module):
    """The per-frame DINO network: normalised pixels (1, 3, p*gh, p*gw)
    -> final-layer-normed patch tokens (1, gh*gw, C). The CLS token and any
    register tokens (DINOv3 ViTs have 4) are dropped.

    Used by the live pipeline and returned by ``export_probe`` (it shares the
    live model's parameters)."""

    def __init__(self, model, num_prefix_tokens=1):
        super().__init__()
        self.model = model
        self.num_prefix_tokens = int(num_prefix_tokens)

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).last_hidden_state[:, self.num_prefix_tokens:, :]


class DinoAppearanceEncoder:
    """Mask descriptors from DINOv2 / DINOv3 (ViT) patch features.

    The frame is resized (bicubic, antialiased) so that its longest edge is
    ``longest_edge`` and both sides are multiples of ``patch_size``; a binary
    mask is area-downsampled onto the same patch grid and used as weights for
    averaging the patch tokens. Descriptors are L2-normalised.
    """

    def __init__(self, model_dir, device, longest_edge=518, patch_size=14, dimensions=None):
        from transformers import AutoModel

        if not os.path.isfile(os.path.join(model_dir, "config.json")):
            raise FileNotFoundError(
                f"DINO weights not found in {model_dir} (DINOv3 weights are gated on Hugging Face "
                "and must be downloaded into weights/dino/<name>/ first)")
        self.device = torch.device(device)
        self.longest_edge = int(longest_edge)
        self.patch_size = int(patch_size)
        model = AutoModel.from_pretrained(
            model_dir, local_files_only=True, attn_implementation="eager",
        )
        self.model_type = model.config.model_type
        if self.model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"{model_dir}: unsupported DINO model type {self.model_type!r}")
        if model.config.patch_size != self.patch_size:
            raise ValueError("dino.patch_size does not match the checkpoint")
        if dimensions is not None and model.config.hidden_size != int(dimensions):
            raise ValueError("dino.dimensions does not match the checkpoint")
        if self.model_type == "dinov2":
            # DINOv2 resizes learned position embeddings (bicubic); DINOv3 uses RoPE.
            model = make_position_interpolation_exportable(model)
        self.model = model.to(self.device).eval()
        self.num_register_tokens = int(getattr(model.config, "num_register_tokens", 0) or 0)
        self.net = DinoPatchTokens(self.model, 1 + self.num_register_tokens).eval()
        self.dimensions = int(model.config.hidden_size)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.reset()

    def reset(self):
        self.feature_map = None
        self.grid_size = None
        self.image_size = None

    def grid_for(self, height, width):
        scale = self.longest_edge / max(height, width)
        grid_h = max(1, int(round(height * scale / self.patch_size)))
        grid_w = max(1, int(round(width * scale / self.patch_size)))
        return grid_h, grid_w

    @torch.inference_mode()
    def preprocess(self, image):
        """HxWx3 uint8 RGB -> normalised (1, 3, 14*gh, 14*gw) pixel tensor."""
        image = np.ascontiguousarray(image)
        height, width = image.shape[:2]
        grid_h, grid_w = self.grid_for(height, width)
        x = torch.from_numpy(image).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, size=(grid_h * self.patch_size, grid_w * self.patch_size),
                          mode="bicubic", align_corners=False, antialias=True)
        return (x - self.mean) / self.std

    @torch.inference_mode()
    def encode(self, image):
        height, width = image.shape[:2]
        grid_h, grid_w = self.grid_for(height, width)
        tokens = self.net(self.preprocess(image))
        self.feature_map = tokens[0].reshape(grid_h, grid_w, -1).permute(2, 0, 1).contiguous()
        self.grid_size = (grid_h, grid_w)
        self.image_size = (height, width)
        return self.feature_map

    @torch.inference_mode()
    def pool_many(self, masks):
        """Descriptors (L2-normalised float32 numpy) for a list of HxW masks.

        Returns None for masks that are empty on the patch grid.
        """
        if self.feature_map is None:
            raise RuntimeError("encode() must be called before pooling descriptors")
        if len(masks) == 0:
            return []
        stacked = np.stack([np.asarray(m, dtype=bool) for m in masks])
        if stacked.shape[1:] != tuple(self.image_size):
            raise ValueError("mask size does not match the encoded image")
        weights = torch.from_numpy(stacked).to(self.device, dtype=torch.float32)[:, None]
        weights = F.interpolate(weights, size=self.grid_size, mode="area")[:, 0]
        mass = weights.flatten(1).sum(dim=1)
        pooled = torch.einsum("khw,chw->kc", weights, self.feature_map)
        pooled = pooled / mass.clamp_min(1e-12)[:, None]
        norms = torch.linalg.vector_norm(pooled, dim=1)
        valid = (mass > 0) & torch.isfinite(norms) & (norms > 0)
        pooled = (pooled / norms.clamp_min(1e-12)[:, None]).cpu().numpy()
        valid = valid.cpu().numpy()
        return [pooled[k] if valid[k] else None for k in range(len(masks))]

    def pool(self, mask):
        return self.pool_many([mask])[0]

    def pool_candidates(self, candidates):
        return self.pool_many(list(candidates))

    def modules(self):
        return {"dino:" + self.model_type: self.model}


# Backwards-compatible name used by earlier code and tests.
DinoV2AppearanceEncoder = DinoAppearanceEncoder
