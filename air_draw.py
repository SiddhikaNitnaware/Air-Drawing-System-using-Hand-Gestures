import cv2
import numpy as np
import onnxruntime as ort

# Load ONNX model
session = ort.InferenceSession("hand_landmark.onnx")

input_name = session.get_inputs()[0].name

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Finger tip indexes in 21-point model
finger_tips = [4, 8, 12, 16, 20]

# Connections for drawing skeleton
connections = [
    (0,1),(1,2),(2,3),(3,4),        # thumb
    (0,5),(5,6),(6,7),(7,8),        # index
    (0,9),(9,10),(10,11),(11,12),   # middle
    (0,13),(13,14),(14,15),(15,16), # ring
    (0,17),(17,18),(18,19),(19,20)  # pinky
]

def preprocess(frame):
    img = cv2.resize(frame, (224,224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2,0,1))
    img = np.expand_dims(img, axis=0)
    return img

def count_fingers(landmarks):
    fingers = 0

    # Compare tip vs lower joint (y axis)
    for tip in finger_tips[1:]:
        if landmarks[tip][1] < landmarks[tip-2][1]:
            fingers += 1

    # Thumb (x comparison)
    if landmarks[4][0] > landmarks[3][0]:
        fingers += 1

    return fingers

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    input_tensor = preprocess(frame)

    outputs = session.run(None, {input_name: input_tensor})
    lm = outputs[0][0]  # 21x3

    h, w, _ = frame.shape

    landmarks = []
    for i in range(21):
        x = int(lm[i][0] * w)
        y = int(lm[i][1] * h)
        landmarks.append((x,y))

    # Draw joints
    for point in landmarks:
        cv2.circle(frame, point, 4, (0,255,0), -1)

    # Draw connections
    for c in connections:
        cv2.line(frame, landmarks[c[0]], landmarks[c[1]], (255,0,255), 2)

    # Count fingers
    fingers = count_fingers(landmarks)

    cv2.putText(frame, f"Fingers: {fingers}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("Hand Tracking (Python 3.12)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()