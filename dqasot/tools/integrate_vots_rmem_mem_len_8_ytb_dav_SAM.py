import sys
from vot.region.io import read_trajectory
import importlib
import glob

import os
from pathlib import Path


import copy
import gc
import time
import datetime as datetime
import json
from typing import List
import pathlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
torch.set_printoptions(linewidth=328)
from tqdm import tqdm
import cv2

sys.path.append('.')
sys.path.append('..')

DIR_PATH = os.path.join(os.path.dirname(__file__), '../')
sys.path.append(DIR_PATH)

import vot_utils

from utils.image import flip_tensor, save_mask
from utils.checkpoint import load_network
from utils.eval import zip_folder

from networks.models import build_vos_model
from networks.engines import build_engine
from networks.engines.aot_engine import AOTEngine, AOTInferEngine
import dataloaders.video_transforms as tr

from segment_anything_hq import sam_model_registry, SamPredictor
# from tools.transfer_predicted_mask2vottype import transfer_mask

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


class AOTTracker(object):
    def __init__(self, cfg, gpu_id):
        self.cfg = cfg
        self.gpu_id = gpu_id
        self.model = build_vos_model(cfg.MODEL_VOS, cfg).cuda(self.gpu_id)
        self.model, _ = load_network(self.model, cfg.TEST_CKPT_PATH, self.gpu_id,)
        self.engine = build_engine(cfg.MODEL_ENGINE,
                                    phase='eval',
                                    aot_model=self.model,
                                    gpu_id=self.gpu_id,
                                    long_term_mem_gap=self.cfg.TEST_LONG_TERM_MEM_GAP,
                                )

        self.transform = transforms.Compose([
            tr.MultiRestrictSize(
                self.cfg.TEST_MIN_SIZE, self.cfg.TEST_MAX_SIZE,
                self.cfg.TEST_FLIP, self.cfg.TEST_MULTISCALE,
                self.cfg.MODEL_ALIGN_CORNERS,
            ),
            tr.MultiToTensor()
        ])
  
        self.model.eval()

    # add the first frame and label
    def add_first_frame(self, frame, mask, object_num): 

        sample = {
            'current_img': frame,
            'current_label': mask,
        }
        sample['meta'] = {
            'obj_num': object_num,
            'height':frame.shape[0],
            'width':frame.shape[1],
        }

        sample = self.transform(sample)

        current_img = sample[0]['current_img']
        current_img = current_img.unsqueeze(0).float().cuda(self.gpu_id, non_blocking=True,)

        current_label = sample[0]['current_label'].unsqueeze(0).float().cuda(self.gpu_id, non_blocking=True)
        _current_label = F.interpolate(
                                current_label,
                                size=current_img.size()[2:], mode="nearest").int()
        self.engine.add_reference_frame(
                                current_img,
                                _current_label,
                                frame_step=0,
                                obj_nums=object_num,
                            )

    
    def track(self, image):
        
        height = image.shape[0]
        width = image.shape[1]
        
        sample = {'current_img': image}
        sample['meta'] = {
            'height': height,
            'width': width,
        }
        sample = self.transform(sample)
        output_height = sample[0]['meta']['height']
        output_width = sample[0]['meta']['width']
        image = sample[0]['current_img'].unsqueeze(0).float().cuda(self.gpu_id, non_blocking=True)

        pred_logit = self.engine.match_propogate_one_frame(image, output_size=(output_height, output_width))

        pred_prob = torch.softmax(pred_logit, dim=1)
        pred_label = torch.argmax(pred_prob, dim=1,
                                    keepdim=True).float()

        _pred_label = F.interpolate(pred_label,
                                    size=self.engine.input_size_2d,
                                    mode="nearest")
        self.engine.update_memory(_pred_label)

        mask = pred_label.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.uint8)
        return mask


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



def get_config(stage: str, exp_name: str, model: str):
    engine_config = importlib.import_module('configs.' + stage)
    return engine_config.EngineConfig(exp_name, model)



config = {
    'exp_name': 'default',
    'model': 'swinb_deaotl',
    #'pretrain_model_path':'results/aotplus_R50_DeAOTL_Temp_pe_Slot_4/pre_vost_2/ckpt/save_step_20000.pth',
    #'pretrain_model_path': 'pretrain_models/aotplus_R50_DeAOTL_ema_20000_510_376.pth',
    #'pretrain_model_path': 'pretrain_models/aotplus_R50_DeAOTL_Temp_pe_Slot_4_ema_20000.pth',
    #'pretrain_model_path': 'pretrain_models/R50_DeAOTL_PRE_YTB_DAV.pth',
    'pretrain_model_path': 'pretrain_models/SwinB_DeAOTL_PRE_YTB_DAV.pth',
    #'pretrain_model_path': 'pretrain_models/SwinB_AOTL_PRE_YTB_DAV.pth',
    #'stage': 'pre_vost',
    'stage': 'pre_ytb_dav',
    'latter_mem_len': 8,
    'fix_random': True,
    'gpu_id': 0,
}




cfg = get_config(config['stage'], config['exp_name'], config['model'])

cfg.LATTER_MEM_LEN = config['latter_mem_len']
cfg.TEST_CKPT_PATH = os.path.join(DIR_PATH, config['pretrain_model_path'])
#cfg.TEST_CKPT_PATH = config['pretrain_model_path']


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


def extract_bounding_box(mask):
    indices = np.where(mask > 0)

    x_min, y_min = np.min(indices[1]), np.min(indices[0])
    x_max, y_max = np.max(indices[1]), np.max(indices[0])
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    return [[x_min, y_min, x_max, y_max]]



def transfer_mask(multi_mask, object_num):

    masks = []

    for obj_idx in range(1, object_num + 1):
        single_mask = np.zeros_like(multi_mask)
        single_mask[multi_mask==obj_idx] = 1
        masks.append(single_mask)

    return masks


tracker = AOTTracker(cfg, config["gpu_id"])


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


tracker.add_first_frame(image, merged_mask, object_num)
mask_size = merged_mask.shape

height, width = merged_mask.shape


sam_checkpoint = "/home/esdft/data/sam_hq_vit_h.pth"
model_type = "vit_h"


device = "cuda"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor = SamPredictor(sam)



while True:
    imagefile = handle.frame()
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
        new_m, max_iou = m, 0.55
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

    handle.report(predicted_masks)











'''while True:
    imagefile = handle.frame()

    if not imagefile:
        break
    image = read_img(imagefile)

    m = tracker.track(image)
    m = F.interpolate(torch.tensor(m)[None, None, :, :], size=mask_size, mode="nearest").numpy().astype(np.uint8)[0][0]
    masks = transfer_mask(m, object_num)
    handle.report(masks)'''
