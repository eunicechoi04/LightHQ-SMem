"""SAM-family box refiners with a common interface.

    set_image(rgb_uint8_HxWx3) -> None
    predict_candidates(box_xyxy) -> list[bool HxW masks]
    predict_candidates_batch(boxes) -> list[list[bool HxW masks]]  (one decoder call)

All masks are at the original image resolution. ``num_proposals`` selects 3
proposals (paper: SAM's multimask outputs) or 1 (see each class).

Each refiner is split into two ``nn.Module`` networks that the live pipeline
calls and that ``hqsmem.export_probe`` returns unchanged (same parameter
objects):

  * ``encoder_net``  normalised, padded image -> image features (once / frame)
  * ``decoder_net``  image features + K boxes -> (K, P, 256, 256) proposal
                     logits and the (K, 3) SAM IoU predictions (once / frame,
                     batched over objects)

Everything else (resize/normalise/pad, coordinate transforms, upsampling of
the low-res logits to the frame and thresholding) is weight-free glue.
"""

import numpy as np
import torch
import torch.nn as nn

from . import _paths  # noqa: F401  (puts third_party on sys.path)
from .interp import bicubic_resize
from .tracker import load_state_dict_strict, resolve_weight_path

SEGMENTER_VARIANTS = {
    # name -> (family, model type, canonical checkpoint under weights_dir)
    "hq_sam_vit_h": ("hq_sam", "vit_h", "refiners/sam_hq_vit_h.pth"),
    "light_hq_sam": ("hq_sam", "vit_tiny", "refiners/sam_hq_vit_tiny.pth"),
    "efficientvit_sam_l0": ("efficientvit_sam", "efficientvit-sam-l0",
                            "refiners/efficientvit_sam_l0.pt"),
}


def _load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint \
            and isinstance(checkpoint["state_dict"], dict):
        checkpoint = checkpoint["state_dict"]
    return checkpoint


def _as_box_array(boxes):
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def box_prompt_embeddings(prompt_encoder, boxes):
    """SAM ``PromptEncoder.forward(points=None, boxes=boxes, masks=None)`` plus
    ``get_dense_pe()``, written without in-place slice updates or empty
    tensors (Core ML friendly). Numerically identical to the package code.

    ``boxes``: (K, 4) xyxy in the encoder's input space (1024 long side).
    Returns sparse (K, 2, C), dense (K, C, h, w), image_pe (1, C, h, w).
    """
    in_h, in_w = prompt_encoder.input_image_size
    coords = (boxes + 0.5).reshape(-1, 2, 2)  # shift to pixel centres
    coords = torch.stack([coords[..., 0] / in_w, coords[..., 1] / in_h], dim=-1)
    corner = prompt_encoder.pe_layer._pe_encoding(coords.to(torch.float))
    corner_type = torch.cat([prompt_encoder.point_embeddings[2].weight,
                             prompt_encoder.point_embeddings[3].weight], dim=0)
    sparse = corner + corner_type.unsqueeze(0)
    emb_h, emb_w = prompt_encoder.image_embedding_size
    dense = prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
        boxes.shape[0], -1, emb_h, emb_w)
    return sparse, dense, prompt_encoder.get_dense_pe()


def _select_top1(logits, iou):
    """logits (K, 3, h, w), iou (K, 3) -> (K, 1, h, w) of the argmax-IoU
    proposal (gather instead of advanced indexing, for export)."""
    best = torch.argmax(iou, dim=1)
    index = best.view(-1, 1, 1, 1).expand(-1, 1, logits.shape[-2], logits.shape[-1])
    return torch.gather(logits, 1, index)


class HQSamImageEncoderNet(nn.Module):
    """HQ-SAM image encoder (ViT-H / TinyViT) plus the image-only HQ-feature
    branch of ``MaskDecoderHQ`` (``embedding_encoder`` + ``compress_vit_feat``),
    which the package recomputes for every prompt batch but depends only on
    the image.

    (1, 3, 1024, 1024) -> image_embeddings (1, 256, 64, 64), hq_features (1, 32, 256, 256)
    """

    def __init__(self, sam):
        super().__init__()
        self.image_encoder = sam.image_encoder
        self.embedding_encoder = sam.mask_decoder.embedding_encoder
        self.compress_vit_feat = sam.mask_decoder.compress_vit_feat

    def forward(self, image):
        features, interm_embeddings = self.image_encoder(image)
        vit_features = interm_embeddings[0].permute(0, 3, 1, 2)
        hq_features = self.embedding_encoder(features) + self.compress_vit_feat(vit_features)
        return features, hq_features


class HQSamPromptDecoderNet(nn.Module):
    """Box prompt encoder + HQ mask decoder.

    proposals (num_proposals=3): sam_multimask_logit_i + hq_logit, i = 1..3
    proposal  (num_proposals=1): sam_multimask_logit_argmax-IoU + hq_logit,
        i.e. exactly ``MaskDecoderHQ.forward(multimask_output=True,
        hq_token_only=False)`` (what ``SamPredictor.predict`` returns).
    """

    def __init__(self, sam, num_proposals):
        super().__init__()
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder
        self.num_proposals = int(num_proposals)

    def forward(self, image_embeddings, hq_features, boxes):
        sparse, dense, image_pe = box_prompt_embeddings(self.prompt_encoder, boxes)
        masks, iou_pred = self.mask_decoder.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            hq_features=hq_features,
        )
        # channels: [single-output token, 3 multimask tokens, HQ token]; the
        # IoU head predicts the first four.
        last = self.mask_decoder.num_mask_tokens - 1
        sam_multi = masks[:, 1:last]
        hq = masks[:, last:last + 1]
        iou_multi = iou_pred[:, 1:last]
        if self.num_proposals == 3:
            logits = sam_multi + hq
        else:
            logits = _select_top1(sam_multi, iou_multi) + hq
        return logits, iou_multi


class EfficientViTSamImageEncoderNet(nn.Module):
    """EfficientViT-SAM image encoder: (1, 3, 512, 512) -> (1, 256, 64, 64)."""

    def __init__(self, sam):
        super().__init__()
        self.image_encoder = sam.image_encoder

    def forward(self, image):
        return self.image_encoder(image)


class EfficientViTSamPromptDecoderNet(nn.Module):
    """Box prompt encoder + SAM mask decoder: the 3 multimask logits, or the
    one with the highest predicted IoU."""

    def __init__(self, sam, num_proposals):
        super().__init__()
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder
        self.num_proposals = int(num_proposals)

    def forward(self, image_embeddings, boxes):
        sparse, dense, image_pe = box_prompt_embeddings(self.prompt_encoder, boxes)
        masks, iou_pred = self.mask_decoder.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
        )
        logits, iou_multi = masks[:, 1:], iou_pred[:, 1:]
        if self.num_proposals == 1:
            logits = _select_top1(logits, iou_multi)
        return logits, iou_multi


class _MatmulBicubicUpSample:
    """Mixin for EfficientViT's ``UpSampleLayer`` (SAM neck: bicubic resize
    of the backbone stages to 64x64): bicubic as two constant-matrix matmuls
    (``hqsmem.interp``), since ``upsample_bicubic2d`` has no Core ML
    conversion. Equal to ``F.interpolate`` up to float rounding; other modes
    fall back to the vendored implementation."""

    def forward(self, x):
        if self.mode != "bicubic" or self.align_corners:
            return super().forward(x)
        if self.size is not None:
            size = tuple(self.size)
        elif self.factor == 1:
            return x
        else:
            size = (x.shape[-2] * self.factor, x.shape[-1] * self.factor)
            if any(s != int(s) for s in size):
                return super().forward(x)
        if tuple(x.shape[-2:]) == size:
            return x
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        return bicubic_resize(x, size)


def make_bicubic_upsampling_exportable(model):
    from efficientvit_sam.ops import UpSampleLayer

    for module in model.modules():
        if isinstance(module, UpSampleLayer) and not isinstance(module, _MatmulBicubicUpSample):
            cls = type(module)
            module.__class__ = type("Exportable" + cls.__name__, (_MatmulBicubicUpSample, cls), {})
    return model


class _RefinerBase:
    name = ""

    def __init__(self, num_proposals):
        if num_proposals not in (1, 3):
            raise ValueError("num_proposals must be 1 or 3")
        self.num_proposals = int(num_proposals)
        self.reset()

    def reset(self):
        self.image_shape = None
        self.input_size = None
        self.features = None

    def predict_candidates(self, box_xyxy):
        return self.predict_candidates_batch([box_xyxy])[0]

    @torch.inference_mode()
    def predict_candidates_batch(self, boxes):
        if self.features is None:
            raise RuntimeError("set_image() must be called before candidate prediction")
        if len(boxes) == 0:
            return []
        masks = self.predict_masks_torch(_as_box_array(boxes))  # (K, P, H, W) bool
        masks = masks.cpu().numpy()
        return [[masks[k, p] for p in range(masks.shape[1])] for k in range(masks.shape[0])]

    @torch.inference_mode()
    def decode_logits(self, boxes):
        """Low-res proposal logits (K, P, 256, 256) and SAM IoU predictions
        (K, 3) for (K, 4) xyxy boxes in original-image pixels."""
        boxes = self.transform.apply_boxes(_as_box_array(boxes), self.image_shape)
        boxes = torch.as_tensor(boxes, dtype=torch.float32, device=self.device)
        return self.decoder_net(*self.features, boxes)

    @torch.inference_mode()
    def predict_masks_torch(self, boxes):
        logits, _ = self.decode_logits(boxes)
        logits = self.model.postprocess_masks(logits, self.input_size, self.image_shape)
        return logits > self.model.mask_threshold

    def networks(self):
        return {"image_encoder": self.encoder_net, "prompt_decoder": self.decoder_net}

    def modules(self):
        return {f"refiner:{self.name}": self.model}


class HQSamRefiner(_RefinerBase):
    """HQ-SAM (ViT-H) / Light HQ-SAM (TinyViT) from segment_anything_hq 0.3.

    ``SamPredictor.predict(box, multimask_output=True)`` returns a single
    mask: the SAM multimask output with the highest predicted IoU plus the
    HQ-token logits. ``num_proposals=1`` reproduces exactly that;
    ``num_proposals=3`` applies the same merge to each of SAM's three
    multimask logits (proposal_i = sam_logit_i + hq_logit, thresholded at 0).
    Pre/post-processing is the package's (ResizeLongestSide(1024) via PIL,
    ``Sam.preprocess``, ``Sam.postprocess_masks``).
    """

    def __init__(self, name, model_type, checkpoint, device, num_proposals=3):
        from segment_anything_hq import sam_model_registry
        from segment_anything_hq.utils.transforms import ResizeLongestSide

        super().__init__(num_proposals)
        self.name = name
        self.device = torch.device(device)
        model = sam_model_registry[model_type](checkpoint=None)
        load_state_dict_strict(model, _load_checkpoint(checkpoint), checkpoint)
        # eval() after loading: TinyViT re-derives its cached attention-bias
        # buffers ('ab') from the loaded parameters in train(False).
        self.model = model.to(self.device).eval()
        self.transform = ResizeLongestSide(self.model.image_encoder.img_size)
        self.encoder_net = HQSamImageEncoderNet(self.model).eval()
        self.decoder_net = HQSamPromptDecoderNet(self.model, self.num_proposals).eval()

    def preprocess(self, image):
        """HxWx3 uint8 RGB -> ((1, 3, 1024, 1024) tensor, resized (h, w))."""
        resized = self.transform.apply_image(np.ascontiguousarray(image))
        x = torch.as_tensor(resized, device=self.device).permute(2, 0, 1).contiguous()[None]
        return self.model.preprocess(x.float()), tuple(resized.shape[:2])

    @torch.inference_mode()
    def set_image(self, image):
        x, input_size = self.preprocess(image)
        self.features = self.encoder_net(x)
        self.input_size = input_size
        self.image_shape = tuple(image.shape[:2])


class EfficientViTSamRefiner(_RefinerBase):
    """EfficientViT-SAM (vendored). The image encoder runs at 512 (long side,
    padded square); prompts and the 256x256 low-res masks live in SAM's
    1024-space, as in upstream ``EfficientViTSamPredictor``."""

    def __init__(self, name, model_name, checkpoint, device, num_proposals=3, image_size=0):
        from efficientvit_sam import create_efficientvit_sam_model
        from segment_anything_hq.utils.transforms import ResizeLongestSide

        super().__init__(num_proposals)
        self.name = name
        self.device = torch.device(device)
        kwargs = {"image_size": int(image_size)} if image_size else {}
        model = create_efficientvit_sam_model(model_name, **kwargs)
        load_state_dict_strict(model, _load_checkpoint(checkpoint), checkpoint)
        self.model = make_bicubic_upsampling_exportable(model).to(self.device).eval()
        # Box transform into the 1024-space (same formula as upstream
        # EfficientViTSamPredictor.apply_boxes).
        self.transform = ResizeLongestSide(self.model.image_size[0])
        self.encoder_net = EfficientViTSamImageEncoderNet(self.model).eval()
        self.decoder_net = EfficientViTSamPromptDecoderNet(self.model, self.num_proposals).eval()

    def preprocess(self, image):
        """HxWx3 uint8 RGB -> ((1, 3, 512, 512) tensor, 1024-space (h, w))."""
        image = np.ascontiguousarray(image)
        x = self.model.transform(image).unsqueeze(0).to(self.device)
        input_size = self.transform.get_preprocess_shape(
            image.shape[0], image.shape[1], self.model.image_size[0])
        return x, tuple(input_size)

    @torch.inference_mode()
    def set_image(self, image):
        x, input_size = self.preprocess(image)
        self.features = (self.encoder_net(x),)
        self.input_size = input_size
        self.image_shape = tuple(image.shape[:2])


def build_refiner(segmenter, weights_dir, device, num_proposals=3, checkpoint="", image_size=0):
    if segmenter not in SEGMENTER_VARIANTS:
        raise ValueError(f"unknown segmenter {segmenter}")
    family, model_type, canonical = SEGMENTER_VARIANTS[segmenter]
    path = resolve_weight_path(weights_dir, checkpoint, canonical)
    if family == "hq_sam":
        if image_size:
            raise ValueError("refiner.image_size is only supported for EfficientViT-SAM")
        return HQSamRefiner(segmenter, model_type, path, device, num_proposals)
    return EfficientViTSamRefiner(segmenter, model_type, path, device, num_proposals, image_size)
