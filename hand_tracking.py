import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Download model if not exists
import urllib.request
import os

model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand landmark model...")
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded successfully!")

# Initialize MediaPipe Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

finger_tips = [4, 8, 12, 16, 20]

# Hand connections for drawing skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Palm
]

def count_fingers(landmarks, handedness):
    fingers = 0
    
    # Thumb (check handedness for left/right)
    if handedness == "Right":
        if landmarks[4][0] > landmarks[3][0]:
            fingers += 1
    else:
        if landmarks[4][0] < landmarks[3][0]:
            fingers += 1
    
    # Index to pinky
    for tip in finger_tips[1:]:
        if landmarks[tip][1] < landmarks[tip-2][1]:
            fingers += 1
    
    return fingers

def draw_hand_landmarks(frame, landmarks):
    h, w, _ = frame.shape
    
    # Convert normalized coordinates to pixel coordinates
    points = []
    for landmark in landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        points.append((x, y))
    
    # Draw connections
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        cv2.line(frame, points[start_idx], points[end_idx], (255, 0, 255), 2)
    
    # Draw landmarks
    for point in points:
        cv2.circle(frame, point, 5, (0, 255, 0), -1)
    
    return points

print("Starting hand tracking... Press ESC to exit")

with HandLandmarker.create_from_options(options) as landmarker:
    frame_timestamp_ms = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect hand landmarks
        detection_result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        
        # Process detected hands
        if detection_result.hand_landmarks:
            for idx, (hand_landmarks, handedness) in enumerate(zip(detection_result.hand_landmarks, detection_result.handedness)):
                # Draw landmarks and get pixel coordinates
                landmarks_pixels = draw_hand_landmarks(frame, hand_landmarks)
                
                # Get hand label
                hand_label = handedness[0].category_name
                fingers = count_fingers(landmarks_pixels, hand_label)
                
                # Display finger count
                y_pos = 50 + (idx * 40)
                cv2.putText(frame, f"{hand_label}: {fingers} fingers", (20, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        cv2.imshow("Hand Tracking", frame)
        
        frame_timestamp_ms += 33  # Approximately 30 FPS
        
        if cv2.waitKey(1) & 0xFF == 27:  # ESC key
            break

cap.release()
cv2.destroyAllWindows()
print("Hand tracking stopped")
