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
import time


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


DATASET = '/cluster/VAST/civalab/public_datasets/LVOS_V1/test_lvos_v1/JPEGImages/'


sequences = sorted(os.listdir(DATASET))


seq_name = sequences[int(sys.argv[1])]
#seq_name = sys.argv[1]

if not os.path.exists(f'{os.getcwd()}/lvos_prediction_test/{seq_name}'):
    os.makedirs(f'{os.getcwd()}/lvos_prediction_test/{seq_name}')


seq = os.path.join(DATASET, seq_name)

imgs_paths = sorted(glob.glob(os.path.join(seq, '*.jpg')))

gt_path = '/cluster/VAST/civalab/public_datasets/LVOS_V1/test_lvos_v1/Annotations/'
gt_frame_path = sorted(glob.glob(f'{gt_path}/{seq_name}/*.png'))

gt_paths = gt_frame_path

print(f'{gt_path}/{seq_name}')

first_frame_path = gt_frame_path[0]


first_img = cv2.imread(imgs_paths[0])
initial_mask = np.array(Image.open(first_frame_path).convert('P'))


object_num = len(np.unique(initial_mask)) - 1
merged_mask = initial_mask
image = first_img


tracker = get_tracker()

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


counter = 0

for img_path in imgs_paths:

    counter += 1

    start_time = time.time()

    frame = read_img(img_path)
    width, height = frame.shape[:2][::-1]

    labels = tracker.track(frame)
    labels = F.interpolate(torch.tensor(labels)[None, None, :, :], size=mask_size, mode="nearest").numpy().astype(np.uint8)[0][0]

    predictor_hq_sam.set_image(frame)
    out_obj_ids, out_mask_logits = predictor.track(frame)

    elapsed_time = time.time() - start_time


    with open('lvos_v1_test_hqsmem.txt', 'a') as f:
        f.write(f'{seq_name}_{counter}\t{str(elapsed_time)}\n')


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


        iou = (dmaot_mask * sam2_mask + 1e-6).sum() / (np.maximum(dmaot_mask, sam2_mask).sum() + 1e-6)
        max_iou = 0.59

        if iou > max_iou:
            m = sam2_mask
        else:
            m = dmaot_mask

        '''m = dmaot_mask
        if np.all(np.unique(dmaot_mask) == 0): 
            continue
        bbox = extract_bounding_box(dmaot_mask)
        input_boxes = torch.tensor(bbox, device=predictor.device)

        transformed_boxes = predictor_hq_sam.transform.apply_boxes_torch(input_boxes, frame.shape[:2])
        masks, scores, _ = predictor_hq_sam.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=True,
        )

        max_iou = 0.59
        for i in range(len(masks)):
            m1 = masks[i]
            score = scores[i]
            max_index = torch.argmax(score).item()
            pred_mask = (m1[max_index, :, :].cpu().numpy().astype(np.uint8))
            #pred_mask = (mask[0, :, :].cpu().numpy().astype(np.uint8))
            iou = (m * pred_mask + 1e-6).sum() / (np.maximum(m, pred_mask).sum() + 1e-6)
            if iou > max_iou:
                m = pred_mask
                max_iou = iou'''

        predicted_masks.append(m)



    pred_label = np.stack([np.zeros_like(predicted_masks[0])] + predicted_masks).argmax(0)
    pred_label = torch.tensor(pred_label).cuda().float().unsqueeze(0).unsqueeze(0)
    _pred_label = F.interpolate(pred_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()



    name = f"{os.path.basename(img_path).split('.')[0]}.png"
    save_mask(_pred_label, f'{os.getcwd()}/lvos_prediction_test/{seq_name}/{name}', squeeze_idx=None)






