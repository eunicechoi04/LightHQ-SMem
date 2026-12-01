
from numpy.lib.type_check import imag
import torch
import torch.nn.functional as F
import os
import sys
import cv2
import importlib
import numpy as np
import math
import random
import collections
import glob

DIR_PATH = '/home/esdft/data/DMAOT-VOTS2023/tracker/'
sys.path.append(DIR_PATH)
import vot_utils
from tools.transfer_predicted_mask2vottype import transfer_mask


from vot.region.io import read_trajectory
from helpers import draw_mask, save_prediction
from PIL import Image

from utils_dmaot import *

Rectangle = collections.namedtuple('Rectangle', ['x', 'y', 'width', 'height'])

def seed_torch(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

seed_torch(1000000007)
torch.set_num_threads(4)
torch.autograd.set_grad_enabled(False)



DATASET = '/cluster/VAST/civalab/results/VOTS_2024/sequences'
#DATASET='/cluster/VAST/civalab/results/development_data_2024/sequences/'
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
image = first_img


predictor = get_sam_hq_predictor()

### init trackers
tracker = get_tracker()

# initialize tracker
tracker.add_first_frame(image, merged_mask, object_num)
mask_size = merged_mask.shape

height, width = first_img.shape[:2]


fourcc = cv2.VideoWriter_fourcc(*"mp4v")

fps = 30
out = cv2.VideoWriter(f'{seq_name}_dmaot.mp4', fourcc, fps, (width, height))

colors = get_colors()

for img_path in imgs_paths:
    imagefile = img_path
    if not imagefile:
        break
    image = read_img(imagefile)
    predictor.set_image(image)
    labels = tracker.track(image)
    labels = F.interpolate(torch.tensor(labels)[None, None, :, :], size=mask_size, mode="nearest").numpy().astype(np.uint8)[0][0]

    predicted_masks = []
    for object_id in range(1, object_num + 1):
        m = (labels == object_id).astype(np.uint8)
        if m.sum() == 0:
          predicted_masks.append(m)
          continue

        bbox = extract_bounding_box(m)

        # handling the no bbox case
        input_boxes = torch.tensor(bbox, device=predictor.device)
        transformed_boxes = predictor.transform.apply_boxes_torch(input_boxes, image.shape[:2])

        masks, scores, _ = predictor.predict_torch(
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
            #pred_mask = (mask[0, :, :].cpu().numpy().astype(np.uint8))
            iou = (m * pred_mask + 1e-6).sum() / (np.maximum(m, pred_mask).sum() + 1e-6)
            if iou > max_iou:
                new_m = pred_mask
                max_iou = iou
        predicted_masks.append(new_m)

    pred_label = np.stack([np.zeros_like(predicted_masks[0])] + predicted_masks).argmax(0)
    pred_label = torch.tensor(pred_label).cuda().float().unsqueeze(0).unsqueeze(0)
    _pred_label = F.interpolate(pred_label,
                                size=image.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()


    combined_mask = _pred_label


    object_numbers = len(np.unique(combined_mask)) - 1

    for i in range(1, object_num+1):
        color = colors[i]
        image[combined_mask == i] = 0.8 * np.array(color, dtype=np.float32) + 0.2 * image[combined_mask == i].astype(np.float32)


    out.write(image)
