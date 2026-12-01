import cv2
import os
import numpy as np
from PIL import Image
import sys


# Set the path to your folder of images
'''seq_name = 'kite-4'
image_folder = f'/cluster/VAST/civalab/results/development_data_2024/sequences/{seq_name}/color'
mask_folder = f"/cluster/VAST/civalab/results/development_data_VOTS_2024_GT/{seq_name}"'''

DATASET = '/cluster/VAST/civalab/public_datasets/MOSE/valid/JPEGImages'

sequences = os.listdir(DATASET)
seq_name = sequences[int(sys.argv[1])]

image_folder = f'/cluster/VAST/civalab/public_datasets/MOSE/valid/JPEGImages/{seq_name}'
mask_folder = f'/cluster/VAST/civalab/public_datasets/MOSE/valid/Annotations/{seq_name}'
#mask_folder = f'/cluster/VAST/civalab/results/DMAOT-VOTS2023/tracker/mose_train_prediction/{seq_name}'

# Get the list of images in the folder (sorted to maintain the order)
masks = sorted([mask for mask in os.listdir(mask_folder) if mask.endswith(".jpg") or mask.endswith(".png")])


# Check if the folder is empty or doesn't contain images
if not masks:
    print("No images found in the folder.")
    exit()


# Read the first image to get the dimensions
#first_image = cv2.imread(os.path.join(image_folder, f'{int(masks[0].split(".")[0])+1:08d}.jpg'))
first_image = cv2.imread(os.path.join(image_folder, f'{masks[0].split(".")[0]}.jpg'))
height, width, layers = first_image.shape

# Set the output video filename and frame rate (e.g., 30 fps)
out_dir = '/cluster/VAST/civalab/results/MOSE_VIDEOS_GT_VALID'
output_video = f'{out_dir}/{seq_name}_GT.mp4'
frame_rate = 30

# Create a VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use 'XVID' for .avi, 'mp4v' for .mp4
video_writer = cv2.VideoWriter(output_video, fourcc, frame_rate, (width, height))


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


# Loop through the images and add them to the video
for mask_name in masks:
    mask_path = os.path.join(mask_folder, mask_name)
    image_name = f'{mask_name.split(".")[0]}.jpg'
    #image_name = f'{int(mask_name.split(".")[0])+1:08d}.jpg'
    image_path = os.path.join(image_folder, image_name)
    mask = Image.open(mask_path)
    mask = np.array(mask) 
    image = cv2.imread(image_path)
    combined_mask = mask
    frame = image

    object_num = len(np.unique(combined_mask)) - 1

    for i in range(1, object_num+1):
        color = colors[i]
        frame[combined_mask == i] = 0.8 * np.array(color, dtype=np.float32) + 0.2 * frame[combined_mask == i].astype(np.float32)


    video_writer.write(frame)

# Release the VideoWriter object
video_writer.release()

print(f"Video created successfully: {output_video}")

