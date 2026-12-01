import argparse
import os
import sys
import cv2
import json
import torch
import numpy as np
import supervision as sv
import pycocotools.mask as mask_util
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection 

sys.path.insert(0, "/cluster/VAST/civalab/results/Grounded-SAM-2")

# --- Configuration ---
GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"
TEXT_PROMPT = "maroon-colored car on the road."

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Environment Settings ---
if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


model_id = GROUNDING_MODEL
processor = AutoProcessor.from_pretrained(model_id)
grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(DEVICE)



def get_bbox_Grounding_Dino(img_path):

    pil_image = Image.open(img_path).convert("RGB") # Ensure RGB for consistency

    inputs = processor(images=pil_image, text=TEXT_PROMPT, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=0.4,
        text_threshold=0.3,
        target_sizes=[pil_image.size[::-1]]
    )

    if not results[0]['scores'].numel():
        return None


    scores = results[0]["scores"].cpu().numpy()
    max_index = np.argmax(scores)

    score = scores[max_index]


    input_boxes = results[0]["boxes"].cpu().numpy()[max_index]
    input_boxes = input_boxes[None, :]


        
    if len(input_boxes) == 0 or score < 0.6:
        return None
    else:
        return input_boxes

