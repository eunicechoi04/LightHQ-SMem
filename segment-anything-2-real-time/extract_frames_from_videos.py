import cv2
import os

# Path to your input video
video_path = 'video_1071.mp4'

# Directory to save frames
output_folder = 'video_1071_frames'
os.makedirs(output_folder, exist_ok=True)

# Open the video
cap = cv2.VideoCapture(video_path)
frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Construct frame filename
    frame_filename = os.path.join(output_folder, f'{frame_idx:05d}.png')

    # Save the frame as PNG
    cv2.imwrite(frame_filename, frame)
    print(f'Saved {frame_filename}')
    frame_idx += 1

cap.release()
print("All frames saved.")

