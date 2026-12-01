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



torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

if torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True






from sam2.build_sam import build_sam2_camera_predictor

sam2_checkpoint = "checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"

predictor = build_sam2_camera_predictor(model_cfg, sam2_checkpoint)


from utils_sam2 import *

cap = cv2.VideoCapture("video_1071.mp4")
ret, frame = cap.read()
width, height = frame.shape[:2][::-1]


predictor.load_first_frame(frame)

if_init = True

using_point = True
using_box = True
using_mask= False

ann_frame_idx = 0
ann_obj_id = (
    1
)


bbox = np.array([[3337, 1552], [3650, 2089]], dtype=np.float32)

points = np.array([[5945, 3263], [5801, 3265], [6116, 3313]])
labels = np.array([1, 1, 1])

frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)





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


def read_img(img_path):
    image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image





#points = np.array([[670, 247]], dtype=np.float32)
#labels = np.array([1], dtype=np.int32)
# bbox = np.array([[600, 214], [765, 286]], dtype=np.float32)

# bbox = np.array([[598, 298], [619, 365]], dtype=np.float32)

# bbox = np.array([[177, 256], [218, 309]], dtype=np.float32)

# bbox1 = np.array([[85, 292], [421, 720]], dtype=np.float32)
# bbox2 = np.array([[1118, 608], [1280, 717]], dtype=np.float32)

frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


if using_box:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx, obj_id=ann_obj_id, bbox=bbox)

    ann_obj_id += 1




if using_point:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx,
        obj_id=ann_obj_id,
        points=points,
        labels=labels,)
    
    ann_obj_id += 1


input_point_2 = np.array([[1457, 1693], [1629, 1882], [1585, 1839], [1625, 1810], [1548, 1820], [1470, 1832], [1450, 1813], [1393, 1743], [1388, 1806], [1294, 1698], [1251, 1646], [1203, 1592], [1187, 1580]])

input_label_2 = np.array([1] * len(input_point_2))



if using_point:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx,
        obj_id=ann_obj_id,
        points=input_point_2,
        labels=input_label_2,)
    
    ann_obj_id += 1



input_point_3 = np.array([[3988, 2595], [4019, 2634], [4069, 2672]])
input_label_3 = np.array([1, 1, 1])


if using_point:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx,
        obj_id=ann_obj_id,
        points=input_point_3,
        labels=input_label_3,)
    
    ann_obj_id += 1



input_point_4 = np.array([[3892, 2495], [3860, 2465], [3829, 2429]])
input_label_4 = np.array([1, 1, 1])


if using_point:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx,
        obj_id=ann_obj_id,
        points=input_point_4,
        labels=input_label_4,)
    
    ann_obj_id += 1



colors = [
    (0, 0, 255),  # Hot pink
    (255, 255, 0),     # red
    (255, 165, 0),   # orange
    (0, 128, 0),     # green
    (128, 0, 128),   # purple
    (75, 0, 130),    # indigo
    (238, 130, 238), # violet
    (0, 255, 255),   # cyan
    (255, 0, 255),   # magenta
    (128, 0, 128),   # purple
    (255, 192, 203), # pink
    (64, 224, 208),  # turquoise
    (0, 255, 0),     # lime
    (255, 215, 0),   # gold
    (192, 192, 192), # silver
    (128, 0, 0),     # maroon
    (0, 128, 128),   # teal
    (0, 0, 128),     # navy
    (128, 128, 0),   # olive
    (165, 42, 42)    # brown
]




ind = 1
output_folder = 'video_1071'

while True:

    ret, frame = cap.read()
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ann_frame_idx += 1
    if not ret:
        break
    width, height = frame.shape[:2][::-1]

    out_obj_ids, out_mask_logits = predictor.track(frame)

    out_mask_logits = [tensor.cpu().squeeze(0) for tensor in out_mask_logits]

    sam2_label = np.stack([np.zeros_like(out_mask_logits[0])] + out_mask_logits).argmax(0)
    sam2_label = torch.tensor(sam2_label).cuda().float().unsqueeze(0).unsqueeze(0)
    sam2_label = F.interpolate(sam2_label,
                                size=frame.shape[:2],
                                mode="nearest").squeeze(0).squeeze(0).cpu().numpy()


    name = f'{output_folder}/{ind:05d}.png'
    save_mask(sam2_label, f'{name}', squeeze_idx=None)


    ind += 1






cap.release()







