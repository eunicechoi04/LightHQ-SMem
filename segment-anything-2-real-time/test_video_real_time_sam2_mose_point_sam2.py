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



from segment_anything_hq import sam_model_registry, SamPredictor



from sam2.build_sam import build_sam2_camera_predictor

'''sam2_checkpoint = "checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"'''


'''sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"'''


sam2_checkpoint = "checkpoints/sam2_hiera_large.pt"
model_cfg = "configs/sam2/sam2_hiera_l.yaml"


predictor = build_sam2_camera_predictor(model_cfg, sam2_checkpoint)




sam_checkpoint = "/cluster/VAST/civalab/results/DMAOT-VOTS2023/tracker/sam_hq_vit_h.pth"
model_type = "vit_h"


device = "cuda"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor_hq_sam = SamPredictor(sam)


_palette = [
    0, 0, 0, 128, 0, 0, 0, 128, 0, 128, 128, 0, 0, 0, 128, 128, 0, 128, 0, 128,
    128, 128, 128, 128, 64, 0, 0, 191, 0, 0, 64, 128, 0, 191, 128, 0, 64, 0,
    128, 191, 0, 128, 64, 128, 128, 191, 128, 128, 0, 64, 0, 128, 64, 0, 0,
    191, 0, 128, 191, 0, 0, 64, 128, 128, 64, 128, 22, 22, 22, 23, 23, 23, 24,
    24, 24, 25, 25, 25, 26, 26, 26, 27, 27, 27, 28, 28, 28, 29, 29, 29, 30, 30,
    30, 31, 31, 31, 32, 32, 32, 33, 33, 33, 34, 34, 34, 35, 35, 35, 36, 36, 36,
    37, 37, 37, 38, 38, 38, 39, 39, 39, 40, 40, 40, 41, 41, 41, 42, 42, 42, 43,
    43, 43, 44, 44, 44, 45, 45, 45, 46, 46, 46, 47, 47, 47, 48, 48, 48, 49, 49,
    49, 50, 50, 50, 51, 51, 51, 52, 52, 52, 53, 53, 53, 54, 54, 54, 55, 55, 55,
    56, 56, 56, 57, 57, 57, 58, 58, 58, 59, 59, 59, 60, 60, 60, 61, 61, 61, 62,
    62, 62, 63, 63, 63, 64, 64, 64, 65, 65, 65, 66, 66, 66, 67, 67, 67, 68, 68,
    68, 69, 69, 69, 70, 70, 70, 71, 71, 71, 72, 72, 72, 73, 73, 73, 74, 74, 74,
    75, 75, 75, 76, 76, 76, 77, 77, 77, 78, 78, 78, 79, 79, 79, 80, 80, 80, 81,
    81, 81, 82, 82, 82, 83, 83, 83, 84, 84, 84, 85, 85, 85, 86, 86, 86, 87, 87,
    87, 88, 88, 88, 89, 89, 89, 90, 90, 90, 91, 91, 91, 92, 92, 92, 93, 93, 93,
    94, 94, 94, 95, 95, 95, 96, 96, 96, 97, 97, 97, 98, 98, 98, 99, 99, 99,
    100, 100, 100, 101, 101, 101, 102, 102, 102, 103, 103, 103, 104, 104, 104,
    105, 105, 105, 106, 106, 106, 107, 107, 107, 108, 108, 108, 109, 109, 109,
    110, 110, 110, 111, 111, 111, 112, 112, 112, 113, 113, 113, 114, 114, 114,
    115, 115, 115, 116, 116, 116, 117, 117, 117, 118, 118, 118, 119, 119, 119,
    120, 120, 120, 121, 121, 121, 122, 122, 122, 123, 123, 123, 124, 124, 124,
    125, 125, 125, 126, 126, 126, 127, 127, 127, 128, 128, 128, 129, 129, 129,
    130, 130, 130, 131, 131, 131, 132, 132, 132, 133, 133, 133, 134, 134, 134,
    135, 135, 135, 136, 136, 136, 137, 137, 137, 138, 138, 138, 139, 139, 139,
    140, 140, 140, 141, 141, 141, 142, 142, 142, 143, 143, 143, 144, 144, 144,
    145, 145, 145, 146, 146, 146, 147, 147, 147, 148, 148, 148, 149, 149, 149,
    150, 150, 150, 151, 151, 151, 152, 152, 152, 153, 153, 153, 154, 154, 154,
    155, 155, 155, 156, 156, 156, 157, 157, 157, 158, 158, 158, 159, 159, 159,
    160, 160, 160, 161, 161, 161, 162, 162, 162, 163, 163, 163, 164, 164, 164,
    165, 165, 165, 166, 166, 166, 167, 167, 167, 168, 168, 168, 169, 169, 169,
    170, 170, 170, 171, 171, 171, 172, 172, 172, 173, 173, 173, 174, 174, 174,
    175, 175, 175, 176, 176, 176, 177, 177, 177, 178, 178, 178, 179, 179, 179,
    180, 180, 180, 181, 181, 181, 182, 182, 182, 183, 183, 183, 184, 184, 184,
    185, 185, 185, 186, 186, 186, 187, 187, 187, 188, 188, 188, 189, 189, 189,
    190, 190, 190, 191, 191, 191, 192, 192, 192, 193, 193, 193, 194, 194, 194,
    195, 195, 195, 196, 196, 196, 197, 197, 197, 198, 198, 198, 199, 199, 199,
    200, 200, 200, 201, 201, 201, 202, 202, 202, 203, 203, 203, 204, 204, 204,
    205, 205, 205, 206, 206, 206, 207, 207, 207, 208, 208, 208, 209, 209, 209,
    210, 210, 210, 211, 211, 211, 212, 212, 212, 213, 213, 213, 214, 214, 214,
    215, 215, 215, 216, 216, 216, 217, 217, 217, 218, 218, 218, 219, 219, 219,
    220, 220, 220, 221, 221, 221, 222, 222, 222, 223, 223, 223, 224, 224, 224,
    225, 225, 225, 226, 226, 226, 227, 227, 227, 228, 228, 228, 229, 229, 229,
    230, 230, 230, 231, 231, 231, 232, 232, 232, 233, 233, 233, 234, 234, 234,
    235, 235, 235, 236, 236, 236, 237, 237, 237, 238, 238, 238, 239, 239, 239,
    240, 240, 240, 241, 241, 241, 242, 242, 242, 243, 243, 243, 244, 244, 244,
    245, 245, 245, 246, 246, 246, 247, 247, 247, 248, 248, 248, 249, 249, 249,
    250, 250, 250, 251, 251, 251, 252, 252, 252, 253, 253, 253, 254, 254, 254,
    255, 255, 255
]


colors = [
    (0, 0, 255),  # Hot pink
    (255, 255, 0),     # red
    (255, 165, 0),   # orange
    (255, 255, 0),   # yellow
    (0, 128, 0),     # green
    (0, 0, 255),     # blue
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



DATASET = '/cluster/VAST/civalab/public_datasets/MOSE/test/JPEGImages/'

sequences = sorted(os.listdir(DATASET))

seq_name = sequences[int(sys.argv[1])]

print(seq_name)

out_dir = '/cluster/VAST/civalab/results/segment-anything-2-real-time/mose_test_prediction/'

if not os.path.exists(f'{out_dir}/{seq_name}'):
    os.makedirs(f'{out_dir}/{seq_name}')


seq = os.path.join(DATASET, seq_name)

imgs_paths = sorted(glob.glob(os.path.join(seq, '*.jpg')))

#gt_path = '/cluster/VAST/civalab/public_datasets/LVOS_valid/valid/Annotations/'
gt_path = '/cluster/VAST/civalab/public_datasets/MOSE/test/Annotations/'
gt_frame_path = sorted(glob.glob(f'{gt_path}/{seq_name}/*.png'))


first_frame_path = gt_frame_path[0]

first_img = cv2.imread(imgs_paths[0])
initial_mask = np.array(Image.open(first_frame_path).convert('P'))



object_num = len(np.unique(initial_mask)) - 1
merged_mask = initial_mask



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

def read_img(img_path):
    image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image



frame = read_img(imgs_paths[0])
width, height = frame.shape[:2][::-1]


predictor.load_first_frame(frame)

if_init = True

using_point = False
using_box = True
using_mask= False

ann_frame_idx = 0
ann_obj_id = 1



def extract_bounding_box(mask):
    indices = np.where(mask > 0)

    x_min, y_min = np.min(indices[1]), np.min(indices[0])
    x_max, y_max = np.max(indices[1]), np.max(indices[0])
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    return [[x_min, y_min, x_max, y_max]]



frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def extract_random_points(mask, obj_id, n):
    """Extracts n random points from a mask where the value matches obj_id."""
    y_indices, x_indices = np.where(mask == obj_id)

    if len(y_indices) == 0:
        return None
    
    # If there are fewer points than requested, return as many as possible
    n = min(n, len(y_indices))

    random_indices = np.random.choice(len(y_indices), size=n, replace=False)
    
    points = [[x_indices[idx], y_indices[idx]] for idx in random_indices]
    
    return points


import numpy as np

def extract_random_points_near_bbox(mask, obj_id, n, margin=5):
    """Extracts n random points that are just outside the bounding box of obj_id."""
    y_indices, x_indices = np.where(mask == obj_id)

    if len(y_indices) == 0:
        return None  # Object not found in the mask
    
    # Compute the bounding box of the object
    y_min, y_max = y_indices.min(), y_indices.max()
    x_min, x_max = x_indices.min(), x_indices.max()

    # Define the expanded bounding box
    y_min_ext, y_max_ext = max(0, y_min - margin), min(mask.shape[0] - 1, y_max + margin)
    x_min_ext, x_max_ext = max(0, x_min - margin), min(mask.shape[1] - 1, x_max + margin)

    # Create a mask for the expanded bounding box region
    all_y, all_x = np.meshgrid(np.arange(mask.shape[0]), np.arange(mask.shape[1]), indexing='ij')

    # Find points in the expanded bounding box but outside the original bounding box
    near_bbox_mask = (
        (all_y >= y_min_ext) & (all_y <= y_max_ext) &  # Within expanded bbox
        (all_x >= x_min_ext) & (all_x <= x_max_ext) &  # Within expanded bbox
        ((all_y < y_min) | (all_y > y_max) | (all_x < x_min) | (all_x > x_max))  # Outside original bbox
    )
    
    y_outside, x_outside = all_y[near_bbox_mask], all_x[near_bbox_mask]

    if len(y_outside) == 0:
        return None  # No valid points found

    # Randomly sample n points from the filtered list
    n = min(n, len(y_outside))
    random_indices = np.random.choice(len(y_outside), size=n, replace=False)
    
    points = [[x_outside[idx], y_outside[idx]] for idx in random_indices]
    
    return points



'''for box in bboxes:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx, obj_id=ann_obj_id, bbox=box)

    ann_obj_id += 1'''

ann_frame_idx = 0
ann_obj_id = 1

for obj in range(1, object_num+1):

    y_indices, x_indices = np.where(merged_mask==obj)
    x_min, x_max = x_indices.min(), x_indices.max()
    y_min, y_max = y_indices.min(), y_indices.max()


    ann_obj_id = obj
    box = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


    '''points = np.array([extract_random_points(merged_mask, obj, 5)], dtype=np.float32)
    labels = np.array([1, 1, 1, 1, 1], np.int32)'''

    points = np.array([extract_random_points_near_bbox(merged_mask, obj, 5)], dtype=np.float32)
    labels = np.array([-1, -1, -1, -1, -1], np.int32)


    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
    frame_idx=ann_frame_idx,
    obj_id=ann_obj_id,
    points=points,
    labels=labels,
    bbox=box,)

def _save_mask(mask, path, squeeze_idx=None):
    if squeeze_idx is not None:
        unsqueezed_mask = mask * 0
        for idx in range(1, len(squeeze_idx)):
            obj_id = squeeze_idx[idx]
            mask_i = mask == idx
            unsqueezed_mask += (mask_i * obj_id).astype(np.uint8)
        mask = unsqueezed_mask
    mask = Image.fromarray(mask).convert('P')
    mask.putpalette(_palette)
    mask.save(path)



def save_mask(mask_tensor, path, squeeze_idx=None):
    # mask = mask_tensor.cpu().numpy().astype('uint8')
    mask = mask_tensor.astype('uint8')
    threading.Thread(target=_save_mask, args=[mask, path, squeeze_idx]).start()
    # _save_mask(mask, path, squeeze_idx)


fourcc = cv2.VideoWriter_fourcc(*"mp4v")

fps = 30
out = cv2.VideoWriter(f'{seq_name}_negative_points_box.mp4', fourcc, fps, (width, height))



for img_path in imgs_paths:


    frame = read_img(img_path)
    width, height = frame.shape[:2][::-1]

    predictor_hq_sam.set_image(frame)

    out_obj_ids, out_mask_logits = predictor.track(frame)

    predicted_masks = []

    for pred_mask in out_mask_logits:
        mask = (pred_mask > 0.0).cpu().numpy()[0]
        # predicted_masks.append(mask)
        '''bbox = extract_bounding_boxes(mask)
        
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
            mask = (masks[max_index, :, :].cpu().numpy().astype(np.uint8))[0]'''

        predicted_masks.append(mask)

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






