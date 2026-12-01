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

# --- Configuration ---
GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"
TEXT_PROMPT = "maroon-colored car on the road."
# Define your input and output folders
INPUT_FOLDER = "/cluster/VAST/civalab/results/VOTS_2024/sequences/carchase/color/" # Your folder containing image frames
OUTPUT_FOLDER = "/cluster/VAST/civalab/results/Grounded-SAM-2/output_masked_frames" # Folder to save results

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Environment Settings ---
if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

SAM_ENCODER_VERSION = "vit_h"
SAM_CHECKPOINT_PATH = "/home/esdft/data/sam_hq_vit_h.pth"

# --- Initialize Models (outside the loop for efficiency) ---
sam = sam_model_registry[SAM_ENCODER_VERSION](checkpoint=SAM_CHECKPOINT_PATH)
sam.to(device=DEVICE)
sam_predictor = SamPredictor(sam)

model_id = GROUNDING_MODEL
processor = AutoProcessor.from_pretrained(model_id)
grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(DEVICE)

# --- Segmentation Function ---
def segment(sam_predictor: SamPredictor, img: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    sam_predictor.set_image(img)

    best_masks = []
    best_scores = []
    for box in xyxy:
        masks, scores, _ = sam_predictor.predict(
            box=box,
            multimask_output=True
        )

        idx = int(np.argmax(scores))
        best_masks.append(masks[idx])
        best_scores.append(scores[idx])

    if not best_scores:
        return np.array([])

    global_idx = int(np.argmax(np.array([s for s in best_scores]))) # Convert scores to numpy arrays on CPU before argmax

    # Ensure the returned mask is a numpy array on CPU
    return best_masks[global_idx]

# --- Create output directory if it doesn't exist ---
Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)

# --- Process all images in the input folder ---
# Get a sorted list of image files to ensure consistent processing order
image_files = sorted([f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])

print(f"Found {len(image_files)} images in '{INPUT_FOLDER}'.")

for i, img_filename in enumerate(image_files):
    img_path = os.path.join(INPUT_FOLDER, img_filename)
    print(f"Processing image {i+1}/{len(image_files)}: {img_filename}")

    try:
        # Load image with PIL for the processor, and with OpenCV for SAM/masking
        pil_image = Image.open(img_path).convert("RGB") # Ensure RGB for consistency
        cv2_image = cv2.imread(img_path)
        
        if cv2_image is None:
            print(f"Warning: Could not read image {img_filename}. Skipping.")
            continue

        # --- Grounding DINO processing ---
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

        input_boxes = results[0]["boxes"].cpu().numpy()

        
        if len(input_boxes) == 0:
            print(f"No objects detected for '{TEXT_PROMPT}' in {img_filename}. Skipping mask generation.")
            # Save the original image if no mask is generated
            output_filepath = os.path.join(OUTPUT_FOLDER, img_filename)
            cv2.imwrite(output_filepath, cv2_image)
            continue


        # --- SAM Segmentation ---
        mask = segment(sam_predictor, cv2_image, input_boxes)


        # Ensure mask is 2D (H, W) and then convert to uint8 (0 or 255)
        # The mask returned by SAM is typically boolean or float.
        # This conversion handles both cases.
        if mask.ndim == 3 and mask.shape[0] == 1: # If mask is (1, H, W)
            mask = mask.squeeze(0)
        
        mask = (mask * 255).astype(np.uint8) #

        # --- Overlaying the mask on the image (using red color) ---
        color_mask = np.zeros_like(cv2_image) #
        color_mask[:, :, 2] = mask  # Red channel (assuming BGR format for OpenCV images)

        alpha = 0.5 #
        overlay = cv2.addWeighted(cv2_image, 1.0, color_mask, alpha, 0) #

        # --- Save the result ---
        output_filepath = os.path.join(OUTPUT_FOLDER, img_filename)


        cv2.imwrite(output_filepath, overlay)
        print(f"Saved masked image to: {output_filepath}")

    except Exception as e:
        print(f"An error occurred while processing {img_filename}: {e}")

print("Processing complete!")
