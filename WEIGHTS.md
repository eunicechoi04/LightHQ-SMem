# LightHQ-SMem model weights (read-only)

Shippable-size weights used by the LightHQ-SMem pipeline. All files are unmodified upstream checkpoints.

| Path | Model | Bytes | SHA-256 | Upstream | Licence |
|---|---|---|---|---|---|
| trackers/DeAOTT_PRE_YTB_DAV.pth | DeAOT-T (MobileNetV2, 1 LSTT layer), 7.2M params | 87227572 | 40f275ead95ccda9efd3dc0df0e047ca6344cee301f905ed6f3aa05a7dfb2706 | yoxu515/aot-benchmark MODEL_ZOO (Google Drive 1ThWIZQS03cYWx1EKNN8MIMnJS5eRowzr) | BSD-3-Clause |
| trackers/DeAOTS_PRE_YTB_DAV.pth | DeAOT-S (MobileNetV2, 2 LSTT layers), 10.2M params | 122843931 | bceac5ac45c4037f2e6753323587ef997f834753152f6faf0e05dc7b54e4bb11 | same (1YwIAV5tBtn5spSFxKLBQBEQGwPHyQlHi) | BSD-3-Clause |
| trackers/DeAOTL_PRE_YTB_DAV.pth | DeAOT-L (MobileNetV2, 3 LSTT layers), 13.2M params | 158464770 | 6fda31296164173ba07af6f1bd62d2a7f885b8b99c6b30935e8231b40587e785 | same (18elNz_wi9JyVBcIUYKhRdL08MA-FqHD5) | BSD-3-Clause |
| refiners/sam_hq_vit_tiny.pth | Light HQ-SAM (TinyViT), 10.6M params | 42526881 | 0f32c075ccdd870ae54db2f7630e7a0878ede5a2b06d05d6fe02c65a82fb7196 | https://huggingface.co/lkeab/hq-sam | Apache-2.0 |
| refiners/efficientvit_sam_l0.pt | EfficientViT-SAM L0, 34.8M params | 139410184 | c4f994b01a16d48bcf2fbbb089448cfbf58fae5811edfa8113c953b8b8cc64b8 | https://huggingface.co/mit-han-lab/efficientvit-sam | Apache-2.0 |
| dino/dinov2-small/ | DINOv2 ViT-S/14 (transformers format), 22M params | 88249960 (safetensors) | see below | https://huggingface.co/facebook/dinov2-small | Apache-2.0 |

Tracker checkpoints contain training state as well as model weights; load the model state dict only, strictly.

Reference-only models (not stored here: each alone exceeds the 200 MB on-device weight budget, so they are only used as the quality reference). The sweep fetches them and verifies these checksums:
- SwinB_DeAOTL_PRE_YTB_DAV_VIP_MOSE_OVIS_LASOT_GOT.pth, 841315732 bytes, sha256 3c9c128715245401ef6e1806aa5f5fb78c4638d2c1b6bfb22aa509b7f5ab7b68, Google Drive 1KTJdR354BtFEGTrA_a4fcKUUHe2woxtn
- sam_hq_vit_h.pth, 2570940653 bytes, sha256 a7ac14a085326d9fa6199c8c698c4f0e7280afdbb974d2c4660ec60877b45e35, https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth
1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d  dino/dinov2-small/config.json
ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1  dino/dinov2-small/model.safetensors
14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828  dino/dinov2-small/preprocessor_config.json
