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
from segment_anything_hq import sam_model_registry, SamPredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection 

sys.path.insert(0, "/cluster/VAST/civalab/results/Grounded-SAM-2")

from get_grounded_sam2_hf_model_bbox import *

# Define your input and output folders
INPUT_FOLDER = "/cluster/VAST/civalab/results/VOTS_2024/sequences/carchase/color/" # Your folder containing image frames
OUTPUT_FOLDER = f"{os.getcwd()}" # Folder to save results

# --- Create output directory if it doesn't exist ---
Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)

# --- Process all images in the input folder ---
# Get a sorted list of image files to ensure consistent processing order
image_files = sorted([f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])

print(f"Found {len(image_files)} images in '{INPUT_FOLDER}'.")




image_files = sorted([f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])

for i in range(2600, len(image_files)):
    img_filename = image_files[i]
    img_path = os.path.join(INPUT_FOLDER, img_filename)

    bbox = get_bbox_Grounding_Dino(img_path)
    print(bbox)
