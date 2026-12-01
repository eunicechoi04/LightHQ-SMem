import os
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from IPython import display
from PIL import Image
from vot.region.io import read_trajectory
import sys
import torch.nn.functional as F
import threading

import argparse
import sys
import json
import torch
import numpy as np
import supervision as sv
import pycocotools.mask as mask_util
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection 

sys.path.insert(0, "/cluster/VAST/civalab/results/Grounded-SAM-2")

from get_grounded_sam2_hf_model_bbox_80 import *

torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

if torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


sys.path.append('/cluster/VAST/civalab/results/segment-anything-2-real-time')


SAM_PATH = os.path.join('/cluster/VAST/civalab/results/segment-anything-2-real-time', 'sam2')
sys.path.append(SAM_PATH)

from vot.region.io import read_trajectory
from vot.region import Special
import vot_utils

from segment_anything_hq import sam_model_registry, SamPredictor



from sam2.build_sam import build_sam2_camera_predictor

'''sam2_checkpoint = "checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"'''


sam2_checkpoint = "/cluster/VAST/civalab/results/segment-anything-2-real-time/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"


# predictor = build_sam2_camera_predictor(model_cfg, sam2_checkpoint)




sam_checkpoint = "/cluster/VAST/civalab/results/DMAOT-VOTS2023/tracker/sam_hq_vit_h.pth"
model_type = "vit_h"


device = "cuda"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor_hq_sam = SamPredictor(sam)


def make_full_size(x, output_sz):
    '''
    zero-pad input x (right and down) to match output_sz
    x: numpy array e.g., binary mask
    output_sz: size of the output [width, height]
    '''
    if x.shape[0] == output_sz[1] and x.shape[1] == output_sz[0]:
        return x
    pad_x = output_sz[0] - x.shape[1]
    if pad_x < 0:
        x = x[:, :x.shape[1] + pad_x]
        # padding has to be set to zero, otherwise pad function fails
        pad_x = 0
    pad_y = output_sz[1] - x.shape[0]
    if pad_y < 0:
        x = x[:x.shape[0] + pad_y, :]
        # padding has to be set to zero, otherwise pad function fails
        pad_y = 0
    return np.pad(x, ((0, pad_y), (0, pad_x)), 'constant', constant_values=0)


handle = vot_utils.VOT("mask", multiobject=True)

objects = handle.objects()
imagefile = handle.frame()
if not imagefile:
    sys.exit(0)

# get first
frame = cv2.imread(imagefile)

# Get merged-mask
merged_mask = np.zeros((frame.shape[0], frame.shape[1]))
object_num = len(objects)
object_id = 1
for object in objects:
    mask = make_full_size(object, (frame.shape[1], frame.shape[0]))
    mask = np.where(mask > 0, object_id, 0)
    merged_mask += mask
    object_id += 1



def extract_bounding_boxes(mask):

    bounding_boxes = []

    for mask_value in np.unique(mask):
        if mask_value == 0:
            continue

        indices = np.where(mask == mask_value)

        x_min, y_min = np.min(indices[1]), np.min(indices[0])
        x_max, y_max = np.max(indices[1]), np.max(indices[0])
        width = x_max - x_min + 1
        height = y_max - y_min + 1

        bounding_boxes.append([x_min, y_min, x_min+width, y_min+height])

    return bounding_boxes


bboxes = extract_bounding_boxes(merged_mask)

def read_img(img_path):
    image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image



width, height = frame.shape[:2][::-1]


# predictor.load_first_frame(frame)

if_init = True

using_point = False
using_box = True
using_mask= False

ann_frame_idx = 0
ann_obj_id = 1



def extract_bounding_box(mask):
    indices = np.where(mask > 0)

    x_min, y_min = np.min(indices[1]), np.min(indices[0])
    x_max, y_max = np.max(indices[1]), np.max(indices[0])
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    return [[x_min, y_min, x_max, y_max]]




'''for box in bboxes:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx, obj_id=ann_obj_id, bbox=box)

    ann_obj_id += 1'''


def restart_sam_with_boxes(frame, bboxes,
                           ann_frame_idx,
                           start_obj_id=1,
                           reset_predictor: bool = True):
    """
    Restart SAM on a fresh set of boxes.

    Args:
      predictor:      SAM predictor instance.
      bboxes:         Iterable of [x1, y1, x2, y2] boxes.
      ann_frame_idx:  Frame index for prompts.
      start_obj_id:   Integer to start counting object IDs from (default=1).
      reset_predictor: If True, calls predictor.reset() before adding prompts.

    This function sends each bbox to the predictor via add_new_prompt
    but does not return any values.
    """
    # Reset predictor state if supported
    predictor = build_sam2_camera_predictor(model_cfg, sam2_checkpoint)
    if reset_predictor and hasattr(predictor, "reset"):
        predictor.reset()

    predictor.load_first_frame(frame)
    obj_id = start_obj_id
    for box in bboxes:
        _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
            frame_idx=ann_frame_idx,
            obj_id=obj_id,
            bbox=box
        )
        obj_id += 1
        break

    return predictor


predictor = restart_sam_with_boxes(frame, bboxes, ann_frame_idx, ann_obj_id,)


height, width = frame.shape[:2]

while True:
    img_path = handle.frame()
    if not img_path:
        break

    name = img_path.split('/')[-3]

    predicted_masks = []

    if name != 'carchase':
        for object_id in range(1, object_num + 1):
            m = (np.zeros((frame.shape[0], frame.shape[1]))).astype(np.uint8)
            predicted_masks.append(m)

        handle.report(predicted_masks)
        continue


    frame = read_img(img_path)
    width, height = frame.shape[:2][::-1]

    predictor_hq_sam.set_image(frame)

    out_obj_ids, out_mask_logits = predictor.track(frame)

    predicted_masks = []

    for pred_mask in out_mask_logits:
        mask = (pred_mask > 0.0).cpu().numpy()[0]
        # predicted_masks.append(mask)
        bbox = extract_bounding_boxes(mask)
        
        if bbox:
            input_boxes = torch.tensor(bbox, device=predictor_hq_sam.device)
            transformed_boxes = predictor_hq_sam.transform.apply_boxes_torch(input_boxes, frame.shape[:2])


            masks, scores, _ = predictor_hq_sam.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed_boxes,
                multimask_output=True,
            )

            max_index = torch.argmax(scores[0]).item()
            mask = (masks[max_index, :, :].cpu().numpy().astype(np.uint8))[0]

        predicted_masks.append(mask.astype(np.uint8))

    pred_label = np.stack([np.zeros_like(predicted_masks[0])] + predicted_masks).argmax(0)
    pred_label = torch.tensor(pred_label).cuda().float().unsqueeze(0).unsqueeze(0)
    _pred_label = F.interpolate(pred_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()


    if _pred_label.sum() == 0:
        bbox = get_bbox_Grounding_Dino(img_path)

        if bbox is not None:
            predictor = restart_sam_with_boxes(frame, bbox, 0, ann_obj_id,)



    if not predicted_masks:
        for object_id in range(1, object_num + 1):
            m = (np.zeros((frame.shape[0], frame.shape[1]))).astype(np.uint8)
            predicted_masks.append(m)


    handle.report(predicted_masks)


