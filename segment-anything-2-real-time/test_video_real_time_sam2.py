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


torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

if torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True



from segment_anything_hq import sam_model_registry, SamPredictor



from sam2.build_sam import build_sam2_camera_predictor

'''sam2_checkpoint = "checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"'''


sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"


predictor = build_sam2_camera_predictor(model_cfg, sam2_checkpoint)




sam_checkpoint = "/cluster/VAST/civalab/results/DMAOT-VOTS2023/tracker/sam_hq_vit_h.pth"
model_type = "vit_h"


device = "cuda"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor_hq_sam = SamPredictor(sam)



def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

# Example usage:
count_parameters(sam)

exit()


'''cap = cv2.VideoCapture("aquarium.mp4")
ret, frame = cap.read()
width, height = frame.shape[:2][::-1]


predictor.load_first_frame(frame)

if_init = True

using_point = False
using_box = True
using_mask= False

ann_frame_idx = 0
ann_obj_id = (
    1
)

points = np.array([[670, 247]], dtype=np.float32)
labels = np.array([1], dtype=np.int32)
# bbox = np.array([[600, 214], [765, 286]], dtype=np.float32)

bbox = np.array([[598, 298], [619, 365]], dtype=np.float32)

frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


if using_box:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx, obj_id=ann_obj_id, bbox=bbox)'''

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




# DATASET = '/cluster/VAST/civalab/results/VOTS_2024/sequences'

'''DATASET = '/cluster/VAST/civalab/results/development_data_2024/sequences'
seq_name = 'cat-18'''

DATASET = '/cluster/VAST/civalab/results/VOTS_2024/sequences/'
seq_name = sys.argv[1]

#seq_name = 'gametarget-1'

# seq_name = 'cat-18'

# seq_name = lines[int(sys.argv[1])]
print(seq_name)
seq = os.path.join(DATASET, seq_name)
print(os.path.join(seq, 'color/*.jpg'))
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


#points = np.array([[670, 247]], dtype=np.float32)
#labels = np.array([1], dtype=np.int32)
# bbox = np.array([[600, 214], [765, 286]], dtype=np.float32)

# bbox = np.array([[598, 298], [619, 365]], dtype=np.float32)

# bbox = np.array([[177, 256], [218, 309]], dtype=np.float32)

# bbox1 = np.array([[85, 292], [421, 720]], dtype=np.float32)
# bbox2 = np.array([[1118, 608], [1280, 717]], dtype=np.float32)


def extract_bounding_box(mask):
    indices = np.where(mask > 0)

    x_min, y_min = np.min(indices[1]), np.min(indices[0])
    x_max, y_max = np.max(indices[1]), np.max(indices[0])
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    return [[x_min, y_min, x_max, y_max]]



frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


for box in bboxes:
    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=ann_frame_idx, obj_id=ann_obj_id, bbox=box)

    ann_obj_id += 1


# print(extract_bounding_boxes(merged_mask))


'''ind = 1
output_folder = 'aquarium'

while True:

    ret, frame = cap.read()
    ann_frame_idx += 1
    if not ret:
        break
    width, height = frame.shape[:2][::-1]

    out_obj_ids, out_mask_logits = predictor.track(frame)


    mask = (out_mask_logits[0] > 0.0).cpu().numpy()[0]

    color = np.array(colors[0], dtype=np.float32)
    frame[mask==1] = 0.7 * color + 0.3 * frame[mask==1].astype(np.uint8)

    image = Image.fromarray(frame)

    image.save(f'{output_folder}/{ind}.png')
    ind += 1




cap.release()'''



ind = 1
output_folder = seq_name



#height, width = merged_mask.shape
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

fps = 30
out = cv2.VideoWriter(f'SAM2/{seq_name}.mp4', fourcc, fps, (width, height))

for img_path in imgs_paths:


    frame = read_img(img_path)
    width, height = frame.shape[:2][::-1]

    predictor_hq_sam.set_image(frame)

    out_obj_ids, out_mask_logits = predictor.track(frame)

    index = 0

    for pred_mask in out_mask_logits:
        mask = (pred_mask > 0.0).cpu().numpy()[0]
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


        color = np.array(colors[index], dtype=np.float32)
        frame[mask==1] = 0.7 * color + 0.3 * frame[mask==1].astype(np.uint8)
        index += 1


    '''mask1 = (out_mask_logits[0] > 0.0).cpu().numpy()[0]
    mask2 = (out_mask_logits[1] > 0.0).cpu().numpy()[0]

    color = np.array(colors[0], dtype=np.float32)
    frame[mask1==1] = 0.7 * color + 0.3 * frame[mask1==1].astype(np.uint8)

    color = np.array(colors[1], dtype=np.float32)
    frame[mask2==1] = 0.7 * color + 0.3 * frame[mask2==1].astype(np.uint8)'''

    #image = Image.fromarray(frame)

    out.write(frame)

    '''image.save(f'{output_folder}/{os.path.basename(img_path)}')
    ind += 1'''





