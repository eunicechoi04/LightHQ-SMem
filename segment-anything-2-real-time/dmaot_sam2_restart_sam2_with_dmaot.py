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
from transfer_predicted_mask2vottype import transfer_mask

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
import vot_utils
from tools.transfer_predicted_mask2vottype import transfer_mask


from vot.region.io import read_trajectory
from helpers import draw_mask, save_prediction

from utils_dmaot import *

from utils_sam2 import *


# predictor = get_sam2_predictor()
predictor_hq_sam = get_sam_hq_predictor()



#DATASET = '/cluster/VAST/civalab/results/development_data_2024/sequences'

DATASET = '/cluster/VAST/civalab/results/VOTS_2024/sequences'
seq_name = sys.argv[1]
seq = os.path.join(DATASET, seq_name)


imgs_paths = sorted(glob.glob(os.path.join(seq, 'color/*.jpg')))
gt_paths = sorted(glob.glob(os.path.join(seq, 'groundtruth*.txt')))
print('gt_paths', gt_paths)

first_img = cv2.imread(imgs_paths[0])
initial_mask = np.zeros(first_img.shape[:2], dtype=np.uint8)
tracks = {}

for i, gt_path in enumerate(gt_paths, 1):
    curr_obj = read_trajectory(gt_path)[0]
    bounds = curr_obj.bounds()
    x1, y1, x2, y2 = bounds
    initial_mask[y1:y2+1, x1:x2+1] = curr_obj.mask * i
    tracks[i] = []





object_num = len(tracks)
merged_mask = initial_mask


tracker = get_tracker()

image = read_img(imgs_paths[0])

# initialize tracker
tracker.add_first_frame(image, merged_mask, object_num)
mask_size = merged_mask.shape

height, width = first_img.shape[:2]

bboxes = extract_bounding_boxes(merged_mask)



frame = read_img(imgs_paths[0])
width, height = frame.shape[:2][::-1]


'''predictor.load_first_frame(frame)

if_init = True

using_point = False
using_box = True
using_mask= False'''

ann_frame_idx = 0
ann_obj_id = 1



frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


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




fourcc = cv2.VideoWriter_fourcc(*"mp4v")

fps = 30
out = cv2.VideoWriter(f'{seq_name}_sam2_restart_with_dmaot.mp4', fourcc, fps, (width, height))


colors = get_colors()


for i in range(len(imgs_paths)):

    img_path = imgs_paths[i]


    frame = read_img(img_path)
    width, height = frame.shape[:2][::-1]

    labels = tracker.track(frame)
    labels = F.interpolate(torch.tensor(labels)[None, None, :, :], size=mask_size, mode="nearest").numpy().astype(np.uint8)[0][0]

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

        predicted_masks.append(mask)

    pred_label = np.stack([np.zeros_like(predicted_masks[0])] + predicted_masks).argmax(0)
    pred_label = torch.tensor(pred_label).cuda().float().unsqueeze(0).unsqueeze(0)
    _pred_label = F.interpolate(pred_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()


    combined_mask = _pred_label

    #combined_mask = labels


    object_numbers = len(np.unique(combined_mask)) - 1

    for i in range(1, object_num+1):
        color = colors[i-1]
        frame[combined_mask == i] = 0.8 * np.array(color, dtype=np.float32) + 0.2 * frame[combined_mask == i].astype(np.float32)


    out.write(frame)

    #labels = tracker.track(frame)
    #labels = F.interpolate(torch.tensor(labels)[None, None, :, :], size=mask_size, mode="nearest").numpy().astype(np.uint8)[0][0]

    ann_frame_idx += 1

    if combined_mask.sum() == 0:
        bbox = extract_bounding_boxes(labels)
        print(bbox)
        if bbox:
            predictor = restart_sam_with_boxes(frame, bbox, 0, ann_obj_id,)










