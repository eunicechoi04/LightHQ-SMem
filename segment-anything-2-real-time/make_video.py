import cv2
import os
import numpy as np

# Set the path to your folder of images
image_folder = '/cluster/VAST/civalab/results/development_data_VOTS_2024_GT/giraffe-15'

# Get the list of images in the folder (sorted to maintain the order)
images = sorted([img for img in os.listdir(image_folder) if img.endswith(".jpg") or img.endswith(".png")])


# Check if the folder is empty or doesn't contain images
if not images:
    print("No images found in the folder.")
    exit()

# Read the first image to get the dimensions
first_image = cv2.imread(os.path.join(image_folder, images[0]))
height, width, layers = first_image.shape

# Set the output video filename and frame rate (e.g., 30 fps)
output_video = 'giraffe-15.mp4'
frame_rate = 30

# Create a VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use 'XVID' for .avi, 'mp4v' for .mp4
video_writer = cv2.VideoWriter(output_video, fourcc, frame_rate, (width, height))

# Loop through the images and add them to the video
for image_name in images:
    image_path = os.path.join(image_folder, image_name)
    image = cv2.imread(image_path)
    video_writer.write(image)

# Release the VideoWriter object
video_writer.release()

print(f"Video created successfully: {output_video}")

