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

torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

if torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


#from utils_sam2 import *


from numpy.lib.type_check import imag
import sys
import importlib
import math
import random
import collections

DIR_PATH = '/home/esdft/data/DMAOT-VOTS2023/tracker/'
sys.path.append(DIR_PATH)

DIR_PATH = '/cluster/VAST/civalab/results/segment-anything-2-real-time/'
sys.path.append(DIR_PATH)

import vot_utils
from tools.transfer_predicted_mask2vottype import transfer_mask


from vot.region.io import read_trajectory
from helpers import draw_mask, save_prediction

from utils_dmaot import *

from utils_sam2 import *



predictor_hq_sam = get_sam_hq_predictor()


handle = vot_utils.VOT("mask", multiobject=True)

objects = handle.objects()
imagefile = handle.frame()
if not imagefile:
    sys.exit(0)

# get first
frame = read_img(imagefile)

# Get merged-mask
merged_mask = np.zeros((frame.shape[0], frame.shape[1]))
object_num = len(objects)
object_id = 1
for object in objects:
    mask = make_full_size(object, (frame.shape[1], frame.shape[0]))
    mask = np.where(mask > 0, object_id, 0)    
    merged_mask += mask
    object_id += 1


tracker = get_tracker()

# initialize tracker
tracker.add_first_frame(frame, merged_mask, object_num)
mask_size = merged_mask.shape

height, width = frame.shape[:2]

bboxes = extract_bounding_boxes(merged_mask)


ann_frame_idx = 0
ann_obj_id = 1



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
    predictor = get_sam2_predictor()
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

    return predictor


predictor = restart_sam_with_boxes(frame, bboxes, ann_frame_idx, ann_obj_id,)


while True:
    imagefile = handle.frame()
    if not imagefile:
        break
    frame = read_img(imagefile)

    width, height = frame.shape[:2][::-1]

    labels = tracker.track(frame)
    labels = F.interpolate(torch.tensor(labels)[None, None, :, :], size=mask_size, mode="nearest").numpy().astype(np.uint8)[0][0]

    predictor_hq_sam.set_image(frame)

    out_obj_ids, out_mask_logits = predictor.track(frame)

    predicted_masks = []

    for pred_mask in out_mask_logits:
        m = (pred_mask > 0.0).cpu().numpy()[0]
        bbox = extract_bounding_boxes(m)
        
        if bbox:
            input_boxes = torch.tensor(bbox, device=predictor_hq_sam.device)
            transformed_boxes = predictor_hq_sam.transform.apply_boxes_torch(input_boxes, frame.shape[:2])


            masks, scores, _ = predictor_hq_sam.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed_boxes,
                multimask_output=True,
            )

            new_m, max_iou = m, 0.59
            for i in range(len(masks)):
                m1 = masks[i]
                score = scores[i]
                max_index = torch.argmax(score).item()
                pred_mask = (m1[max_index, :, :].cpu().numpy().astype(np.uint8))
                iou = (m * pred_mask + 1e-6).sum() / (np.maximum(m, pred_mask).sum() + 1e-6)
                if iou > max_iou:
                    new_m = pred_mask
                    max_iou = iou

            predicted_masks.append(new_m.astype(np.uint8))


    pred_label = np.stack([np.zeros_like(predicted_masks[0])] + predicted_masks).argmax(0)
    pred_label = torch.tensor(pred_label).cuda().float().unsqueeze(0).unsqueeze(0)
    _pred_label = F.interpolate(pred_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()




    if _pred_label.sum() == 0 and len(np.unique(labels)) - 1 == object_num:
        bbox = extract_bounding_boxes(labels)

        if bbox:
            predictor = restart_sam_with_boxes(frame, bbox, 0, ann_obj_id,)


    if not predicted_masks:
        for object_id in range(1, object_num + 1):
            m = (np.zeros((frame.shape[0], frame.shape[1]))).astype(np.uint8)
            predicted_masks.append(m)


    handle.report(predicted_masks)





