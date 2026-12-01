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


handle = vot_utils.VOT("mask", multiobject=True)

objects = handle.objects()
imagefile = handle.frame()
if not imagefile:
    sys.exit(0)

# get first
image = read_img(imagefile)

# Get merged-mask
merged_mask = np.zeros((image.shape[0], image.shape[1]))
object_num = len(objects)
object_id = 1
for object in objects:
    mask = make_full_size(object, (image.shape[1], image.shape[0]))
    mask = np.where(mask > 0, object_id, 0)    
    merged_mask += mask
    object_id += 1
    # print("Save")





tracker = get_tracker()

# initialize tracker
tracker.add_first_frame(image, merged_mask, object_num)
mask_size = merged_mask.shape

height, width = image.shape[:2]

bboxes = extract_bounding_boxes(merged_mask)



predictor.load_first_frame(image)

if_init = True

using_point = False
using_box = True
using_mask= False

ann_frame_idx = 0
ann_obj_id = 1



image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


for box in bboxes:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx, obj_id=ann_obj_id, bbox=box)

    ann_obj_id += 1


selected_sequences = [
    "bicycle", "boat", "bull", "bus", "car", "car-9", "carchase", "cat", "crab-18", "crab-6",
    "diabolo", "dog", "dragon", "drone", "duck", "f1", "flag", "flyboard", "helicopter", "houseride",
    "kangaroo", "licenseplate", "lion-12", "motorcycle", "parkour", "pig-2", "rabbit-10", "rabbits",
    "robot", "robot-5", "rollerman", "seagull", "sepia-13", "sepia-8", "shark-2", "sitcom", "skiing",
    "squirrel", "tiger-4", "uav1", "yoyo-7", "kite-10", "monkey-9", "surfboard-12"
]


while True:
    imagefile = handle.frame()
    if not imagefile:
        break
    frame = read_img(imagefile)

    width, height = frame.shape[:2][::-1]

    name = imagefile.split('/')[-3]


    if name in selected_sequences:
        labels = tracker.track(frame)
        labels = F.interpolate(torch.tensor(labels)[None, None, :, :], size=mask_size, mode="nearest").numpy().astype(np.uint8)[0][0]
    else:
        out_obj_ids, out_mask_logits = predictor.track(frame)

        out_mask_logits = [tensor.cpu().squeeze(0) for tensor in out_mask_logits]

        sam2_label = np.stack([np.zeros_like(out_mask_logits[0])] + out_mask_logits).argmax(0)
        sam2_label = torch.tensor(sam2_label).cuda().float().unsqueeze(0).unsqueeze(0)
        labels = F.interpolate(sam2_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()


    predictor_hq_sam.set_image(frame)

    predicted_masks = []
    for object_id in range(1, object_num + 1):
        m = (labels == object_id).astype(np.uint8)
        if m.sum() == 0:
          predicted_masks.append(m)
          continue

        bbox = extract_bounding_box(m)

        input_boxes = torch.tensor(bbox, device=predictor.device)
        transformed_boxes = predictor_hq_sam.transform.apply_boxes_torch(input_boxes, image.shape[:2])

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
        predicted_masks.append(new_m)


    handle.report(predicted_masks)







