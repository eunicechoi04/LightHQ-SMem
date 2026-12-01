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
import vot_utils
from tools.transfer_predicted_mask2vottype import transfer_mask


from vot.region.io import read_trajectory
from helpers import draw_mask, save_prediction

from utils_dmaot import *

from utils_sam2 import *


predictor = get_sam2_predictor()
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


predictor.load_first_frame(frame)

if_init = True

using_point = False
using_box = True
using_mask= False

ann_frame_idx = 0
ann_obj_id = 1



frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


for box in bboxes:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx, obj_id=ann_obj_id, bbox=box)

    ann_obj_id += 1


def get_masks_scores(predictor_hq_sam, given_mask, frame):
    bbox = extract_bounding_box(given_mask)

    if bbox is None:
        return None, None  # or return empty mask/score

    input_boxes = torch.tensor(bbox, device=predictor.device)

    transformed_boxes = predictor_hq_sam.transform.apply_boxes_torch(input_boxes, frame.shape[:2])
    masks, scores, _ = predictor_hq_sam.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=True,
    )

    return masks, scores


fourcc = cv2.VideoWriter_fourcc(*"mp4v")

fps = 30
out = cv2.VideoWriter(f'{seq_name}_sam2_dmaot_score_selection.mp4', fourcc, fps, (width, height))


colors = get_colors()

max_iou = 0.59

for img_path in imgs_paths:


    frame = read_img(img_path)
    width, height = frame.shape[:2][::-1]

    predictor_hq_sam.set_image(frame)

    out_obj_ids, out_mask_logits = predictor.track(frame)

    labels = tracker.track(frame)
    labels = F.interpolate(torch.tensor(labels)[None, None, :, :], size=mask_size, mode="nearest").numpy().astype(np.uint8)[0][0]

    out_mask_logits = [tensor.cpu().squeeze(0) for tensor in out_mask_logits]

    sam2_label = np.stack([np.zeros_like(out_mask_logits[0])] + out_mask_logits).argmax(0)
    sam2_label = torch.tensor(sam2_label).cuda().float().unsqueeze(0).unsqueeze(0)
    sam2_label = F.interpolate(sam2_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()




    predicted_masks = []
    for object_id in range(1, object_num + 1):
        dmaot_mask = (labels == object_id).astype(np.uint8)
        sam2_mask = (sam2_label == object_id).astype(np.uint8)
        if sam2_mask.sum() == 0 and dmaot_mask.sum() == 0:
          out.write(frame)
          continue


        '''iou = (dmaot_mask * sam2_mask + 1e-6).sum() / (np.maximum(dmaot_mask, sam2_mask).sum() + 1e-6)

        if iou > max_iou:
            dmaot_mask = sam2_mask

        m = dmaot_mask
        if np.all(np.unique(dmaot_mask) == 0): 
            continue'''
        '''bbox = extract_bounding_box(dmaot_mask)
        input_boxes = torch.tensor(bbox, device=predictor.device)

        transformed_boxes = predictor_hq_sam.transform.apply_boxes_torch(input_boxes, frame.shape[:2])
        masks, scores, _ = predictor_hq_sam.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=True,
        )'''

        masks_dmaot, scores_dmaot = get_masks_scores(predictor_hq_sam, dmaot_mask, frame)
        masks_sam2, scores_sam2 = get_masks_scores(predictor_hq_sam, sam2_mask, frame)

        if not scores_dmaot:
            masks, scores = masks_sam2, scores_sam2
        elif not scores_sam2:
            masks, scores = masks_dmaot, scores_dmaot
        else:
            if scores_dmaot.item() > scores_sam2.item():
                masks, scores = masks_dmaot, scores_dmaot
            else:
                masks, scores = masks_sam2, scores_sam2


        for i in range(len(masks)):
            m1 = masks[i]
            score = scores[i]
            max_index = torch.argmax(score).item()
            m = (m1[max_index, :, :].cpu().numpy().astype(np.uint8))

        predicted_masks.append(m)


    if not predicted_masks:
        out.write(frame)
        continue


    pred_label = np.stack([np.zeros_like(predicted_masks[0])] + predicted_masks).argmax(0)
    pred_label = torch.tensor(pred_label).cuda().float().unsqueeze(0).unsqueeze(0)
    _pred_label = F.interpolate(pred_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()


    combined_mask = _pred_label


    object_numbers = len(np.unique(combined_mask)) - 1

    for i in range(1, object_num+1):
        color = colors[i]
        frame[combined_mask == i] = 0.8 * np.array(color, dtype=np.float32) + 0.2 * frame[combined_mask == i].astype(np.float32)


    out.write(frame)







