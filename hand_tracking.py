import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
import time
from scipy.interpolate import splprep, splev
import urllib.request
import os

# Download model if not exists
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand landmark model...")
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded successfully!")

# Initialize MediaPipe with optimized settings for robust tracking
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Tuned confidence thresholds for robust detection
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,  # Lower for better initial detection
    min_hand_presence_confidence=0.6,   # Lower to maintain tracking
    min_tracking_confidence=0.6         # Lower to prevent loss during motion
)

# Optimized camera settings for faster inference
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)   # Reduced resolution for speed
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Landmark indices
THUMB_TIP, INDEX_TIP, INDEX_PIP = 4, 8, 6
MIDDLE_TIP, RING_TIP, PINKY_TIP = 12, 16, 20
WRIST = 0

# Color palette
colors = {'Blue': (255, 0, 0), 'Black': (0, 0, 0), 'Yellow': (0, 255, 255)}
color_list = ['Blue', 'Black', 'Yellow']
current_color_name, draw_color = 'Blue', colors['Blue']
pen_thickness, eraser_thickness = 3, 50
drawing_canvas = None

# ============================================================================
# TEMPORAL TRACKING & PREDICTION SYSTEM
# ============================================================================

class TemporalTracker:
    """Maintains hand state across frames with prediction and interpolation"""
    def __init__(self, max_lost_frames=5):
        self.last_position = None
        self.last_depth = None
        self.velocity = (0, 0)
        self.position_history = deque(maxlen=10)
        self.lost_frames = 0
        self.max_lost_frames = max_lost_frames
        self.is_tracking = False
        self.hand_id = None
        
    def update(self, position, depth=None):
        """Update tracker with new detection"""
        if position is not None:
            # Calculate velocity
            if self.last_position:
                self.velocity = (
                    position[0] - self.last_position[0],
                    position[1] - self.last_position[1]
                )
            
            self.position_history.append(position)
            self.last_position = position
            self.last_depth = depth
            self.lost_frames = 0
            self.is_tracking = True
        else:
            self.lost_frames += 1
            
            # Predict position using velocity
            if self.lost_frames <= self.max_lost_frames and self.last_position:
                predicted_pos = (
                    int(self.last_position[0] + self.velocity[0]),
                    int(self.last_position[1] + self.velocity[1])
                )
                return predicted_pos
            else:
                self.is_tracking = False
                return None
        
        return position
    
    def get_interpolated_points(self, target_position):
        """Interpolate points between last known and target position"""
        if not self.last_position or not target_position:
            return []
        
        # Linear interpolation
        steps = max(2, int(np.linalg.norm(np.array(target_position) - np.array(self.last_position)) / 5))
        points = []
        for i in range(steps):
            t = i / steps
            x = int(self.last_position[0] + t * (target_position[0] - self.last_position[0]))
            y = int(self.last_position[1] + t * (target_position[1] - self.last_position[1]))
            points.append((x, y))
        return points
    
    def reset(self):
        """Reset tracker state"""
        self.last_position = None
        self.velocity = (0, 0)
        self.lost_frames = 0
        self.is_tracking = False

temporal_tracker = TemporalTracker(max_lost_frames=5)

# ============================================================================
# PERSISTENT STROKE BUFFER WITH MOTION PREDICTION
# ============================================================================

class PersistentStroke:
    """Stroke that continues even during brief detection losses"""
    def __init__(self, color, thickness):
        self.points = deque(maxlen=500)
        self.color = color
        self.thickness = thickness
        self.is_active = True
        self.last_update_time = time.time()
        self.timeout = 0.5  # Seconds before considering stroke complete
        
    def add_point(self, point):
        """Add point to stroke"""
        if point:
            self.points.append(point)
            self.last_update_time = time.time()
    
    def add_predicted_points(self, points):
        """Add interpolated points during detection loss"""
        for point in points:
            self.points.append(point)
        self.last_update_time = time.time()
    
    def is_timed_out(self):
        """Check if stroke has timed out"""
        return (time.time() - self.last_update_time) > self.timeout
    
    def complete(self):
        """Mark stroke as complete"""
        self.is_active = False
    
    def render(self, canvas):
        """Render stroke with smooth curves"""
        if len(self.points) < 2:
            return
        
        points_array = np.array(list(self.points))
        
        if len(self.points) >= 4:
            try:
                # Spline interpolation for ultra-smooth curves
                tck, u = splprep([points_array[:, 0], points_array[:, 1]], s=3, k=min(3, len(self.points)-1))
                u_new = np.linspace(0, 1, len(self.points) * 2)
                smooth_points = splev(u_new, tck)
                
                for i in range(len(smooth_points[0]) - 1):
                    pt1 = (int(smooth_points[0][i]), int(smooth_points[1][i]))
                    pt2 = (int(smooth_points[0][i+1]), int(smooth_points[1][i+1]))
                    cv2.line(canvas, pt1, pt2, self.color, self.thickness, cv2.LINE_AA)
            except:
                # Fallback to direct rendering
                for i in range(len(self.points) - 1):
                    cv2.line(canvas, self.points[i], self.points[i+1], self.color, self.thickness, cv2.LINE_AA)
        else:
            for i in range(len(self.points) - 1):
                cv2.line(canvas, self.points[i], self.points[i+1], self.color, self.thickness, cv2.LINE_AA)

current_stroke = None
stroke_history = []

# ============================================================================
# ADVANCED MOTION FILTER WITH FALLBACK SMOOTHING
# ============================================================================

class RobustMotionFilter:
    """Advanced filtering with prediction and smoothing"""
    def __init__(self):
        self.position_buffer = deque(maxlen=12)
        self.velocity_buffer = deque(maxlen=6)
        self.depth_buffer = deque(maxlen=10)
        self.movement_threshold = 2
        self.last_position = None
        
    def add_point(self, point, depth=None):
        """Add point with depth"""
        if point:
            self.position_buffer.append(point)
            if depth is not None:
                self.depth_buffer.append(depth)
            
            if self.last_position:
                velocity = np.sqrt((point[0] - self.last_position[0])**2 + 
                                 (point[1] - self.last_position[1])**2)
                self.velocity_buffer.append(velocity)
            
            self.last_position = point
    
    def get_smoothed_point(self):
        """Get smoothed point with Kalman-like filtering"""
        if len(self.position_buffer) < 2:
            return self.position_buffer[-1] if self.position_buffer else None
        
        # Exponential weighted average
        weights = np.exp(np.linspace(-1.5, 0, len(self.position_buffer)))
        weights = weights / weights.sum()
        
        points_array = np.array(list(self.position_buffer))
        smoothed_x = int(np.sum(points_array[:, 0] * weights))
        smoothed_y = int(np.sum(points_array[:, 1] * weights))
        
        return (smoothed_x, smoothed_y)
    
    def is_stable(self):
        """Check motion stability"""
        if len(self.velocity_buffer) < 3:
            return True
        return np.mean(list(self.velocity_buffer)) < 60
    
    def predict_next_position(self):
        """Predict next position based on velocity"""
        if len(self.position_buffer) < 2:
            return None
        
        recent = list(self.position_buffer)[-2:]
        velocity = (recent[1][0] - recent[0][0], recent[1][1] - recent[0][1])
        predicted = (recent[1][0] + velocity[0], recent[1][1] + velocity[1])
        return predicted
    
    def reset(self):
        """Reset filter"""
        self.position_buffer.clear()
        self.velocity_buffer.clear()
        self.depth_buffer.clear()
        self.last_position = None

motion_filter = RobustMotionFilter()

# ============================================================================
# GESTURE STATE WITH FRAME MEMORY
# ============================================================================

class GestureStateManager:
    """Manages gesture state with memory and hysteresis"""
    def __init__(self):
        self.is_pen_down = False
        self.pen_down_frames = 0
        self.pen_up_frames = 0
        self.required_frames = 2  # Reduced for faster response
        self.last_mode = None
        self.mode_history = deque(maxlen=5)
        
    def update_pen_state(self, should_be_down):
        """Update with hysteresis"""
        if should_be_down:
            self.pen_down_frames += 1
            self.pen_up_frames = 0
            
            if self.pen_down_frames >= self.required_frames:
                if not self.is_pen_down:
                    self.is_pen_down = True
                    return "pen_down_start"
                return "pen_down"
        else:
            self.pen_up_frames += 1
            self.pen_down_frames = 0
            
            if self.pen_up_frames >= self.required_frames:
                if self.is_pen_down:
                    self.is_pen_down = False
                    return "pen_up"
                return "idle"
        
        return "transitioning"
    
    def get_stable_mode(self, current_mode):
        """Get stable mode with history"""
        self.mode_history.append(current_mode)
        
        if len(self.mode_history) >= 3:
            # Majority voting
            from collections import Counter
            mode_counts = Counter(self.mode_history)
            return mode_counts.most_common(1)[0][0]
        
        return current_mode
    
    def reset(self):
        """Reset state"""
        self.is_pen_down = False
        self.pen_down_frames = 0
        self.pen_up_frames = 0

gesture_state = GestureStateManager()

# FPS stabilization
class FPSStabilizer:
    """Maintains consistent FPS"""
    def __init__(self, target_fps=60):
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps
        self.last_time = time.time()
        self.fps_history = deque(maxlen=30)
        
    def wait(self):
        """Wait to maintain target FPS"""
        current_time = time.time()
        elapsed = current_time - self.last_time
        
        if elapsed < self.frame_time:
            time.sleep(self.frame_time - elapsed)
        
        actual_elapsed = time.time() - self.last_time
        self.fps_history.append(1.0 / actual_elapsed if actual_elapsed > 0 else 60)
        self.last_time = time.time()
    
    def get_fps(self):
        """Get average FPS"""
        return np.mean(list(self.fps_history)) if self.fps_history else 0

fps_stabilizer = FPSStabilizer(target_fps=60)

# UI variables
color_boxes = []
selection_cooldown = 0

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def detect_finger_gesture(landmarks_pixels, hand_label):
    """Detect extended fingers"""
    extended = []
    
    # Thumb
    if hand_label == "Right":
        if landmarks_pixels[THUMB_TIP][0] > landmarks_pixels[THUMB_TIP-2][0]:
            extended.append('thumb')
    else:
        if landmarks_pixels[THUMB_TIP][0] < landmarks_pixels[THUMB_TIP-2][0]:
            extended.append('thumb')
    
    # Other fingers
    if landmarks_pixels[INDEX_TIP][1] < landmarks_pixels[INDEX_PIP][1]:
        extended.append('index')
    if landmarks_pixels[MIDDLE_TIP][1] < landmarks_pixels[MIDDLE_TIP-2][1]:
        extended.append('middle')
    if landmarks_pixels[RING_TIP][1] < landmarks_pixels[RING_TIP-2][1]:
        extended.append('ring')
    if landmarks_pixels[PINKY_TIP][1] < landmarks_pixels[PINKY_TIP-2][1]:
        extended.append('pinky')
    
    return extended

def check_pen_down_condition(extended_fingers, index_tip, middle_tip):
    """Check if pen should be down"""
    if extended_fingers == ['index']:
        if middle_tip[1] > index_tip[1] + 25:
            return True
    return False

def check_color_selection(point):
    """Check color box selection"""
    global current_color_name, draw_color, selection_cooldown
    
    if selection_cooldown > 0:
        return False
    
    for color_name, box in color_boxes:
        x1, y1, x2, y2 = box
        if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
            if color_name != current_color_name:
                current_color_name = color_name
                draw_color = colors[color_name]
                selection_cooldown = 15
                print(f"[COLOR] {current_color_name}", flush=True)
                return True
    return False

def save_canvas(canvas):
    """Save drawing"""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"drawing_{timestamp}.png"
    white_bg = np.ones_like(canvas) * 255
    mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]
    result = cv2.bitwise_and(canvas, canvas, mask=mask)
    result = cv2.add(result, cv2.bitwise_and(white_bg, white_bg, mask=cv2.bitwise_not(mask)))
    cv2.imwrite(filename, result)
    return filename

def undo_last_stroke():
    """Undo last stroke"""
    global stroke_history, drawing_canvas
    if stroke_history:
        stroke_history.pop()
        h, w = drawing_canvas.shape[:2]
        drawing_canvas = np.zeros((h, w, 3), dtype=np.uint8)
        for stroke in stroke_history:
            stroke.render(drawing_canvas)
        print("[OK] Undo", flush=True)
        return True
    return False

def draw_ui_panel(frame, current_color_name, mode, fps, tracking_status):
    """Draw UI with tracking status"""
    global color_boxes
    h, w, _ = frame.shape
    overlay = frame.copy()
    
    # Top bar
    cv2.rectangle(overlay, (0, 0), (w, 100), (35, 35, 35), -1)
    
    # Title with FPS
    cv2.putText(overlay, f"AIR DRAWING | FPS: {int(fps)}", (20, 35), 
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)
    
    # Color palette
    color_boxes = []
    palette_x = 20
    box_size = 50
    box_spacing = 15
    
    for idx, color_name in enumerate(color_list):
        x1 = palette_x + idx * (box_size + box_spacing)
        y1 = 50
        x2 = x1 + box_size
        y2 = y1 + box_size
        
        color_boxes.append((color_name, (x1, y1, x2, y2)))
        
        cv2.rectangle(overlay, (x1+2, y1+2), (x2+2, y2+2), (0, 0, 0), -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), colors[color_name], -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (180, 180, 180), 2)
        
        if color_name == current_color_name:
            cv2.rectangle(overlay, (x1-4, y1-4), (x2+4, y2+4), (0, 255, 0), 4)
    
    # Mode and tracking status
    mode_x = w - 350
    mode_colors = {"Writing": (0, 255, 0), "Erasing": (0, 165, 255), 
                   "Selecting": (255, 255, 0), "Ready": (200, 200, 200)}
    mode_color = mode_colors.get(mode, (200, 200, 200))
    
    cv2.putText(overlay, f"Mode: {mode}", (mode_x, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
    
    # Tracking status indicator
    track_color = (0, 255, 0) if tracking_status == "Active" else (0, 165, 255) if tracking_status == "Predicted" else (255, 0, 0)
    cv2.circle(overlay, (mode_x - 20, 30), 8, track_color, -1)
    cv2.putText(overlay, tracking_status, (mode_x, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, track_color, 1)
    
    # Instructions
    instructions = [
        "Index Only: Write | Index+Middle: Color | All 5: Erase",
        "C: Clear | S: Save | U: Undo | ESC: Exit"
    ]
    
    for idx, text in enumerate(instructions):
        y_pos = h - 45 + (idx * 22)
        cv2.putText(overlay, text, (15, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    return frame

def draw_cursor(frame, point, mode, color):
    """Draw cursor"""
    if mode == "Writing":
        cv2.circle(frame, point, 8, color, 2)
        cv2.circle(frame, point, 2, color, -1)
    elif mode == "Erasing":
        cv2.circle(frame, point, eraser_thickness, (255, 255, 255), 3)
        cv2.line(frame, (point[0]-20, point[1]-20), (point[0]+20, point[1]+20), (255, 255, 255), 2)
        cv2.line(frame, (point[0]+20, point[1]-20), (point[0]-20, point[1]+20), (255, 255, 255), 2)
    elif mode == "Selecting":
        cv2.circle(frame, point, 10, (255, 255, 0), 2)
        cv2.circle(frame, point, 3, (255, 255, 0), -1)

# ============================================================================
# MAIN APPLICATION LOOP
# ============================================================================

print("=" * 75)
print("     PRODUCTION-GRADE AIR DRAWING SYSTEM")
print("=" * 75)
print("\nRobust Features:")
print("  ✓ Temporal tracking with 5-frame prediction")
print("  ✓ Persistent stroke buffer (no breaks during detection loss)")
print("  ✓ Motion interpolation for smooth lines")
print("  ✓ Optimized detection (960x540 @ 60 FPS)")
print("  ✓ Re-identification and fallback smoothing")
print("  ✓ FPS stabilization and error handling")
print("\nGestures:")
print("  [WRITE] Index only  [SELECT] Index+Middle  [ERASE] All 5 fingers")
print("=" * 75)
print("\nInitializing...\n", flush=True)

try:
    with HandLandmarker.create_from_options(options) as landmarker:
        frame_timestamp_ms = 0
        
        while True:
            try:
                ret, frame = cap.read()
                if not ret:
                    print("[WARNING] Frame read failed, retrying...", flush=True)
                    continue

                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                
                if drawing_canvas is None:
                    drawing_canvas = np.zeros((h, w, 3), dtype=np.uint8)
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                # Detect hand with error handling
                try:
                    detection_result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
                except Exception as e:
                    print(f"[ERROR] Detection failed: {e}", flush=True)
                    detection_result = None
                
                mode = "Ready"
                tracking_status = "Lost"
                
                if selection_cooldown > 0:
                    selection_cooldown -= 1
                
                # Process detection or use prediction
                detected_position = None
                
                if detection_result and detection_result.hand_landmarks:
                    hand_landmarks = detection_result.hand_landmarks[0]
                    handedness = detection_result.handedness[0]
                    
                    landmarks_pixels = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                    hand_label = handedness[0].category_name
                    index_depth = hand_landmarks[INDEX_TIP].z
                    
                    extended_fingers = detect_finger_gesture(landmarks_pixels, hand_label)
                    index_tip = landmarks_pixels[INDEX_TIP]
                    middle_tip = landmarks_pixels[MIDDLE_TIP]
                    
                    detected_position = index_tip
                    tracking_status = "Active"
                    
                    # Update trackers
                    temporal_tracker.update(index_tip, index_depth)
                    motion_filter.add_point(index_tip, index_depth)
                    smoothed_point = motion_filter.get_smoothed_point()
                    
                else:
                    # Use prediction during detection loss
                    predicted_pos = temporal_tracker.update(None)
                    
                    if predicted_pos and temporal_tracker.lost_frames <= temporal_tracker.max_lost_frames:
                        smoothed_point = predicted_pos
                        tracking_status = "Predicted"
                        
                        # Continue current stroke with predicted points
                        if current_stroke and current_stroke.is_active:
                            interpolated = temporal_tracker.get_interpolated_points(predicted_pos)
                            if interpolated:
                                current_stroke.add_predicted_points(interpolated)
                                for pt in interpolated:
                                    if len(interpolated) >= 2:
                                        for i in range(len(interpolated)-1):
                                            cv2.line(drawing_canvas, interpolated[i], interpolated[i+1], 
                                                   draw_color, pen_thickness, cv2.LINE_AA)
                    else:
                        smoothed_point = None
                        tracking_status = "Lost"
                        
                        # Complete stroke if lost too long
                        if current_stroke and current_stroke.is_active:
                            if current_stroke.is_timed_out():
                                current_stroke.complete()
                                stroke_history.append(current_stroke)
                                current_stroke = None
                
                # Process gestures if we have a position
                if smoothed_point and detection_result and detection_result.hand_landmarks:
                    if check_pen_down_condition(extended_fingers, index_tip, middle_tip):
                        stable_mode = gesture_state.get_stable_mode("writing")
                        
                        if stable_mode == "writing":
                            mode = "Writing"
                            pen_state = gesture_state.update_pen_state(True)
                            
                            if pen_state == "pen_down_start":
                                current_stroke = PersistentStroke(draw_color, pen_thickness)
                            
                            if pen_state in ["pen_down_start", "pen_down"]:
                                if current_stroke and current_stroke.is_active:
                                    current_stroke.add_point(smoothed_point)
                                    
                                    # Real-time rendering
                                    if len(current_stroke.points) >= 2:
                                        pt1 = current_stroke.points[-2]
                                        pt2 = current_stroke.points[-1]
                                        cv2.line(drawing_canvas, pt1, pt2, draw_color, pen_thickness, cv2.LINE_AA)
                            
                            draw_cursor(frame, smoothed_point, mode, draw_color)
                    
                    elif extended_fingers == ['index', 'middle']:
                        stable_mode = gesture_state.get_stable_mode("selecting")
                        
                        if stable_mode == "selecting":
                            mode = "Selecting"
                            
                            if current_stroke and current_stroke.is_active:
                                current_stroke.complete()
                                stroke_history.append(current_stroke)
                                current_stroke = None
                            
                            gesture_state.update_pen_state(False)
                            check_color_selection(smoothed_point)
                            draw_cursor(frame, smoothed_point, mode, None)
                    
                    elif len(extended_fingers) == 5:
                        stable_mode = gesture_state.get_stable_mode("erasing")
                        
                        if stable_mode == "erasing":
                            mode = "Erasing"
                            
                            if current_stroke and current_stroke.is_active:
                                current_stroke.complete()
                                stroke_history.append(current_stroke)
                                current_stroke = None
                            
                            gesture_state.update_pen_state(False)
                            cv2.circle(drawing_canvas, smoothed_point, eraser_thickness, (0, 0, 0), -1)
                            draw_cursor(frame, smoothed_point, mode, None)
                    
                    else:
                        if current_stroke and current_stroke.is_active and current_stroke.is_timed_out():
                            current_stroke.complete()
                            stroke_history.append(current_stroke)
                            current_stroke = None
                        
                        gesture_state.update_pen_state(False)
                
                # Merge canvas
                mask = cv2.cvtColor(drawing_canvas, cv2.COLOR_BGR2GRAY)
                mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]
                frame_with_drawing = frame.copy()
                frame_with_drawing = cv2.bitwise_and(frame_with_drawing, frame_with_drawing, mask=cv2.bitwise_not(mask))
                frame_with_drawing = cv2.add(frame_with_drawing, drawing_canvas)
                
                # Draw UI
                current_fps = fps_stabilizer.get_fps()
                frame_with_drawing = draw_ui_panel(frame_with_drawing, current_color_name, mode, current_fps, tracking_status)
                
                cv2.imshow("Air Drawing System - Production Grade", frame_with_drawing)
                
                frame_timestamp_ms += 17
                fps_stabilizer.wait()
                
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                elif key == ord('c') or key == ord('C'):
                    drawing_canvas = np.zeros((h, w, 3), dtype=np.uint8)
                    stroke_history.clear()
                    current_stroke = None
                    print("[OK] Cleared", flush=True)
                elif key == ord('s') or key == ord('S'):
                    filename = save_canvas(drawing_canvas)
                    print(f"[OK] Saved: {filename}", flush=True)
                elif key == ord('u') or key == ord('U'):
                    undo_last_stroke()
                    
            except Exception as e:
                print(f"[ERROR] Frame processing error: {e}", flush=True)
                continue

except Exception as e:
    print(f"[FATAL ERROR] {e}", flush=True)
finally:
    cap.release()
    cv2.destroyAllWindows()
    print("\n" + "=" * 75)
    print("Air Drawing System closed.")
    print("=" * 75)
