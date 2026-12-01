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


from utils_sam2 import *


predictor = get_sam2_predictor()


DATASET = '/cluster/VAST/civalab/public_datasets/MOSE/valid/JPEGImages/'


sequences = sorted(os.listdir(DATASET))


seq_name = sequences[int(sys.argv[1])]

print(seq_name)

#seq_name = sys.argv[1]

if not os.path.exists(f'{os.getcwd()}/sam2_mose_prediction/{seq_name}'):
    os.makedirs(f'{os.getcwd()}/sam2_mose_prediction/{seq_name}')


seq = os.path.join(DATASET, seq_name)

imgs_paths = sorted(glob.glob(os.path.join(seq, '*.jpg')))

gt_path = '/cluster/VAST/civalab/public_datasets/MOSE/valid/Annotations/'
gt_frame_path = sorted(glob.glob(f'{gt_path}/{seq_name}/*.png'))

gt_paths = gt_frame_path


first_frame_path = gt_frame_path[0]


first_img = cv2.imread(imgs_paths[0])
initial_mask = np.array(Image.open(first_frame_path).convert('P'))


object_num = len(np.unique(initial_mask)) - 1
merged_mask = initial_mask
image = first_img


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

    frame = read_img(img_path)
    width, height = frame.shape[:2][::-1]

    out_obj_ids, out_mask_logits = predictor.track(frame)

    out_mask_logits = [tensor.cpu().squeeze(0) for tensor in out_mask_logits]

    sam2_label = np.stack([np.zeros_like(out_mask_logits[0])] + out_mask_logits).argmax(0)
    sam2_label = torch.tensor(sam2_label).cuda().float().unsqueeze(0).unsqueeze(0)
    sam2_label = F.interpolate(sam2_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()






    name = f"{os.path.basename(img_path).split('.')[0]}.png"
    save_mask(sam2_label, f'{os.getcwd()}/sam2_mose_prediction/{seq_name}/{name}', squeeze_idx=None)






