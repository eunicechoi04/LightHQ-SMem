
#from numpy.lib.type_check import imag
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
Rectangle = collections.namedtuple('Rectangle', ['x', 'y', 'width', 'height'])



DIR_PATH = os.path.dirname(__file__)
sys.path.append(DIR_PATH)

print(DIR_PATH)

SAM_PATH = os.path.join(os.path.dirname(__file__), 'sam2')
sys.path.append(SAM_PATH)



print(SAM_PATH)

import vot_utils
from tools.transfer_predicted_mask2vottype import transfer_mask


from torchvision import transforms

def seed_torch(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = True

seed_torch(1000000007)
torch.set_num_threads(4)
torch.autograd.set_grad_enabled(False)



import os
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from IPython import display
from PIL import Image
#from vot.region.io import read_trajectory



torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

if torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


from sam2.build_sam import build_sam2_camera_predictor

'''sam2_checkpoint = f"{DIR_PATH}/checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"'''



sam2_checkpoint = f"{DIR_PATH}/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"



predictor = build_sam2_camera_predictor(model_cfg, sam2_checkpoint)


from segment_anything_hq import sam_model_registry, SamPredictor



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


def read_img(img_path):
    image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image




# get first frame and mask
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

# set cfg

mask_size = merged_mask.shape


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

predictor.load_first_frame(image)


ann_frame_idx = 0
ann_obj_id = 1

for box in bboxes:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx, obj_id=ann_obj_id, bbox=box)

    ann_obj_id += 1

while True:
    imagefile = handle.frame()
    if not imagefile:
        break
    image = read_img(imagefile)
    out_obj_ids, out_mask_logits = predictor.track(image)

    predictor_hq_sam.set_image(image)

    pred_masks = []

    for pred_mask in out_mask_logits:
        #mask = (pred_mask > 0.0).cpu().numpy()[0]
        m = (pred_mask > 0.0).cpu().numpy()[0].astype(np.uint8)
        bbox = extract_bounding_boxes(m)
        
       	if bbox:
            input_boxes = torch.tensor(bbox, device=predictor_hq_sam.device)
            transformed_boxes = predictor_hq_sam.transform.apply_boxes_torch(input_boxes, image.shape[:2])


            masks, scores, _ = predictor_hq_sam.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed_boxes,
                multimask_output=True,
            )


        max_iou = 0.50
        for i in range(len(masks)):
            m1 = masks[i]
            score = scores[i]
            max_index = torch.argmax(score).item()
            pred_mask = (m1[max_index, :, :].cpu().numpy().astype(np.uint8))
            #pred_mask = (mask[0, :, :].cpu().numpy().astype(np.uint8))
            iou = (m * pred_mask + 1e-6).sum() / (np.maximum(m, pred_mask).sum() + 1e-6)
            if iou > max_iou:
                m = pred_mask
                max_iou = iou

        pred_masks.append(m)

    #m = np.zeros(image.shape[:2], dtype=np.uint8)
    #masks = transfer_mask(m, object_num)
    handle.report(pred_masks)
