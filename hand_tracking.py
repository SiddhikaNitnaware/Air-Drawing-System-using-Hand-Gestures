"""
Production-Ready Air Drawing System - Fixed Landmark Projection
Implements proper MediaPipe processing without coordinate breaking
"""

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

# ============================================================================
# MEDIAPIPE INITIALIZATION - PROPER CONFIGURATION
# ============================================================================

# Download model if not exists
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand landmark model...")
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded!")

# CRITICAL: Proper MediaPipe configuration with tasks API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.85,  # HIGH for tracking
    min_tracking_confidence=0.85        # HIGH prevents drops
)

# CRITICAL: Fixed camera resolution - no resizing
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Landmark indices
WRIST, THUMB_TIP, INDEX_TIP, INDEX_PIP, INDEX_MCP = 0, 4, 8, 6, 5
MIDDLE_TIP, MIDDLE_PIP, RING_TIP, PINKY_TIP = 12, 10, 16, 20

# Drawing configuration
colors = {'Blue': (255, 0, 0), 'Black': (0, 0, 0), 'Yellow': (0, 255, 255)}
color_list = ['Blue', 'Black', 'Yellow']
current_color_name, draw_color = 'Blue', colors['Blue']
pen_thickness, eraser_thickness = 3, 50
drawing_canvas = None

# Frame stabilization - INCREASED for smoother writing
last_seen_time = time.time()
frame_stabilization_timeout = 0.5  # 500ms grace period (increased)
use_previous_landmarks = False
previous_landmarks = None
consecutive_detections = 0
required_detections = 3  # Need 3 consecutive detections to start

# ============================================================================
# ADAPTIVE MOTION FILTER
# ============================================================================

class AdaptiveMotionFilter:
    """Speed-based adaptive smoothing"""
    def __init__(self):
        self.position_buffer = deque(maxlen=12)
        self.velocity_history = deque(maxlen=6)
        self.last_position = None
        self.last_time = time.time()
        
    def add_point(self, point):
        """Add point and calculate velocity"""
        current_time = time.time()
        
        if point:
            self.position_buffer.append(point)
            
            if self.last_position:
                dt = current_time - self.last_time
                if dt > 0:
                    dx = point[0] - self.last_position[0]
                    dy = point[1] - self.last_position[1]
                    velocity = np.sqrt(dx**2 + dy**2) / dt
                    self.velocity_history.append(velocity)
            
            self.last_position = point
            self.last_time = current_time
    
    def get_smoothed_point(self):
        """Adaptive smoothing based on velocity"""
        if len(self.position_buffer) < 2:
            return self.position_buffer[-1] if self.position_buffer else None
        
        avg_velocity = np.mean(list(self.velocity_history)) if self.velocity_history else 0
        
        # Adaptive window
        if avg_velocity < 100:
            window = min(8, len(self.position_buffer))
        elif avg_velocity < 300:
            window = min(5, len(self.position_buffer))
        else:
            window = min(3, len(self.position_buffer))
        
        recent_points = list(self.position_buffer)[-window:]
        weights = np.exp(np.linspace(-1, 0, len(recent_points)))
        weights = weights / weights.sum()
        
        points_array = np.array(recent_points)
        smoothed_x = int(np.sum(points_array[:, 0] * weights))
        smoothed_y = int(np.sum(points_array[:, 1] * weights))
        
        return (smoothed_x, smoothed_y)
    
    def get_velocity(self):
        """Get current velocity"""
        return np.mean(list(self.velocity_history)) if self.velocity_history else 0
    
    def reset(self):
        """Reset filter"""
        self.position_buffer.clear()
        self.velocity_history.clear()
        self.last_position = None

motion_filter = AdaptiveMotionFilter()

# ============================================================================
# PEN STATE DETECTOR - Distance-based
# ============================================================================

class PenStateDetector:
    """Distance-based pen detection with better stability"""
    def __init__(self):
        self.pen_down_threshold = 35  # Lowered threshold
        self.pen_up_threshold = 55
        self.is_pen_down = False
        self.state_history = deque(maxlen=8)  # Increased history
        self.pen_down_count = 0
        self.pen_up_count = 0
        
    def detect_pen_state(self, landmarks_pixels):
        """Detect pen state using distances with hysteresis"""
        index_tip = landmarks_pixels[INDEX_TIP]
        middle_tip = landmarks_pixels[MIDDLE_TIP]
        ring_tip = landmarks_pixels[RING_TIP]
        pinky_tip = landmarks_pixels[PINKY_TIP]
        index_pip = landmarks_pixels[INDEX_PIP]
        
        # Calculate distances
        index_middle_dist = np.linalg.norm(np.array(index_tip) - np.array(middle_tip))
        index_ring_dist = np.linalg.norm(np.array(index_tip) - np.array(ring_tip))
        
        # Check if index is extended (tip above pip)
        index_extended = index_tip[1] < index_pip[1] - 20
        
        # Pen down: index extended AND far from other fingers
        is_pen_down_now = (index_extended and 
                          index_middle_dist > self.pen_down_threshold and 
                          index_ring_dist > self.pen_down_threshold)
        
        self.state_history.append(is_pen_down_now)
        
        # Count consecutive states
        if is_pen_down_now:
            self.pen_down_count += 1
            self.pen_up_count = 0
        else:
            self.pen_up_count += 1
            self.pen_down_count = 0
        
        # Strong hysteresis - need many frames to change state
        if not self.is_pen_down:
            # Need 5 consecutive pen-down detections to start writing
            if self.pen_down_count >= 5:
                self.is_pen_down = True
                return "pen_down_start"
        else:
            # Need 8 consecutive pen-up detections to stop writing
            if self.pen_up_count >= 8:
                self.is_pen_down = False
                return "pen_up"
        
        return "pen_down" if self.is_pen_down else "pen_up"
    
    def detect_gesture(self, landmarks_pixels):
        """Detect other gestures"""
        index_tip = landmarks_pixels[INDEX_TIP]
        middle_tip = landmarks_pixels[MIDDLE_TIP]
        
        # Check if all fingers extended (erase)
        index_y = landmarks_pixels[INDEX_TIP][1]
        middle_y = landmarks_pixels[MIDDLE_TIP][1]
        ring_y = landmarks_pixels[RING_TIP][1]
        pinky_y = landmarks_pixels[PINKY_TIP][1]
        pip_avg = (landmarks_pixels[INDEX_PIP][1] + landmarks_pixels[MIDDLE_PIP][1]) / 2
        
        if (index_y < pip_avg - 10 and middle_y < pip_avg - 10 and 
            ring_y < pip_avg - 10 and pinky_y < pip_avg - 10):
            return "erase"
        
        # Index and middle close (color select)
        index_middle_dist = np.linalg.norm(np.array(index_tip) - np.array(middle_tip))
        if index_middle_dist < 25:
            return "color_select"
        
        return "none"
    
    def reset(self):
        """Reset state"""
        self.is_pen_down = False
        self.state_history.clear()
        self.pen_down_count = 0
        self.pen_up_count = 0

pen_detector = PenStateDetector()

# ============================================================================
# NATURAL STROKE MANAGER
# ============================================================================

class NaturalStroke:
    """Natural pen-on-paper stroke with better continuity"""
    def __init__(self, color, thickness):
        self.points = deque(maxlen=2000)  # Increased capacity
        self.color = color
        self.thickness = thickness
        self.is_active = True
        self.last_point_time = time.time()
        self.min_point_distance = 1  # Reduced for smoother lines
        
    def add_point(self, point):
        """Add point with minimal distance check"""
        if not point:
            return False
        
        if len(self.points) > 0:
            last_point = self.points[-1]
            distance = np.linalg.norm(np.array(point) - np.array(last_point))
            if distance < self.min_point_distance:
                return False
        
        self.points.append(point)
        self.last_point_time = time.time()
        return True
    
    def get_age(self):
        """Get stroke age"""
        return time.time() - self.last_point_time
    
    def should_complete(self):
        """Check if should complete - INCREASED timeout"""
        return self.get_age() > 1.0  # 1 second timeout
    
    def complete(self):
        """Complete stroke"""
        self.is_active = False
    
    def render_realtime(self, canvas, start_idx=0):
        """Real-time rendering"""
        if len(self.points) < 2 or start_idx >= len(self.points) - 1:
            return
        
        points_list = list(self.points)
        for i in range(max(start_idx, 0), len(points_list) - 1):
            cv2.line(canvas, points_list[i], points_list[i+1], 
                    self.color, self.thickness, cv2.LINE_AA)
    
    def render_smooth(self, canvas):
        """Smooth rendering with splines"""
        if len(self.points) < 2:
            return
        
        points_array = np.array(list(self.points))
        
        if len(self.points) >= 6:
            try:
                tck, u = splprep([points_array[:, 0], points_array[:, 1]], 
                                s=4, k=min(3, len(self.points)-1))
                u_new = np.linspace(0, 1, len(self.points) * 2)
                smooth_points = splev(u_new, tck)
                
                for i in range(len(smooth_points[0]) - 1):
                    pt1 = (int(smooth_points[0][i]), int(smooth_points[1][i]))
                    pt2 = (int(smooth_points[0][i+1]), int(smooth_points[1][i+1]))
                    cv2.line(canvas, pt1, pt2, self.color, self.thickness, cv2.LINE_AA)
            except:
                self.render_realtime(canvas)
        else:
            self.render_realtime(canvas)

current_stroke = None
stroke_history = []
last_rendered_idx = [0]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

color_boxes = []
selection_cooldown = 0

def check_color_selection(point):
    """Check color selection"""
    global current_color_name, draw_color, selection_cooldown
    
    if selection_cooldown > 0:
        return False
    
    for color_name, box in color_boxes:
        x1, y1, x2, y2 = box
        if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
            if color_name != current_color_name:
                current_color_name = color_name
                draw_color = colors[color_name]
                selection_cooldown = 20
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
            stroke.render_smooth(drawing_canvas)
        print("[OK] Undo", flush=True)
        return True
    return False

def draw_ui(frame, mode, fps):
    """Draw UI"""
    global color_boxes
    h, w, _ = frame.shape
    overlay = frame.copy()
    
    # Top bar
    cv2.rectangle(overlay, (0, 0), (w, 85), (30, 30, 30), -1)
    
    # Title
    cv2.putText(overlay, f"AIR DRAWING | FPS: {int(fps)}", (12, 28), 
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
    
    # Color palette
    color_boxes = []
    palette_x = 12
    box_size = 42
    
    for idx, color_name in enumerate(color_list):
        x1 = palette_x + idx * (box_size + 10)
        y1 = 40
        x2 = x1 + box_size
        y2 = y1 + box_size
        
        color_boxes.append((color_name, (x1, y1, x2, y2)))
        
        cv2.rectangle(overlay, (x1+2, y1+2), (x2+2, y2+2), (0, 0, 0), -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), colors[color_name], -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (150, 150, 150), 2)
        
        if color_name == current_color_name:
            cv2.rectangle(overlay, (x1-3, y1-3), (x2+3, y2+3), (0, 255, 0), 3)
    
    # Mode
    mode_x = w - 280
    mode_colors = {"Writing": (0, 255, 0), "Erasing": (0, 165, 255), 
                   "Selecting": (255, 255, 0), "Ready": (180, 180, 180)}
    mode_color = mode_colors.get(mode, (180, 180, 180))
    
    cv2.putText(overlay, f"Mode: {mode}", (mode_x, 28), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, mode_color, 2)
    
    # Instructions
    instructions = [
        "Index Extended: Write | Index+Middle Together: Color | All Fingers: Erase",
        "C: Clear | S: Save | U: Undo | ESC: Exit"
    ]
    
    for idx, text in enumerate(instructions):
        y_pos = h - 38 + (idx * 19)
        cv2.putText(overlay, text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    return frame

def draw_cursor(frame, point, mode, color):
    """Draw cursor"""
    if mode == "Writing":
        cv2.circle(frame, point, 7, color, 2)
        cv2.circle(frame, point, 2, color, -1)
    elif mode == "Erasing":
        cv2.circle(frame, point, eraser_thickness, (255, 255, 255), 3)
        cv2.line(frame, (point[0]-18, point[1]-18), (point[0]+18, point[1]+18), (255, 255, 255), 2)
        cv2.line(frame, (point[0]+18, point[1]-18), (point[0]-18, point[1]+18), (255, 255, 255), 2)
    elif mode == "Selecting":
        cv2.circle(frame, point, 8, (255, 255, 0), 2)
        cv2.circle(frame, point, 2, (255, 255, 0), -1)

# ============================================================================
# MAIN APPLICATION - PROPER MEDIAPIPE PROCESSING
# ============================================================================

print("=" * 75)
print("     FIXED AIR DRAWING SYSTEM - Proper Landmark Projection")
print("=" * 75)
print("\nCritical Fixes:")
print("  ✓ No frame resizing before processing")
print("  ✓ Proper RGB conversion with writeable flag")
print("  ✓ High tracking confidence (0.85)")
print("  ✓ Frame stabilization (150ms grace period)")
print("  ✓ Fixed camera resolution (640x480)")
print("  ✓ Coordinates from SAME frame used in processing")
print("\nGestures:")
print("  [WRITE] Index extended  [SELECT] Index+Middle  [ERASE] All fingers")
print("=" * 75)
print("\nInitializing...\n", flush=True)

fps_history = deque(maxlen=30)
last_time = time.time()
frame_timestamp_ms = 0

try:
    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Frame read failed", flush=True)
                continue

            frame = cv2.flip(frame, 1)
            
            # CRITICAL: Get dimensions from THIS frame
            h, w, _ = frame.shape
            
            if drawing_canvas is None:
                drawing_canvas = np.zeros((h, w, 3), dtype=np.uint8)
            
            # CRITICAL: Proper MediaPipe processing
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False  # Performance optimization
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            
            try:
                results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            except Exception as e:
                print(f"[ERROR] Detection: {e}", flush=True)
                results = None
            
            image_rgb.flags.writeable = True
            
            mode = "Ready"
            current_time = time.time()
            
            if selection_cooldown > 0:
                selection_cooldown -= 1
            
            # CRITICAL: Frame stabilization
            if results and results.hand_landmarks:
                last_seen_time = current_time
                use_previous_landmarks = False
                consecutive_detections += 1
                
                hand_landmarks = results.hand_landmarks[0]
                
                # CRITICAL: Use dimensions from SAME frame
                landmarks_pixels = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                
                # Store for stabilization
                previous_landmarks = landmarks_pixels
                
                # Get index finger position
                index_tip = landmarks_pixels[INDEX_TIP]
                
                # Update motion filter
                motion_filter.add_point(index_tip)
                smoothed_point = motion_filter.get_smoothed_point()
                
                # Only process gestures after stable detection
                if consecutive_detections >= required_detections:
                    # Detect pen state
                    pen_state = pen_detector.detect_pen_state(landmarks_pixels)
                    gesture = pen_detector.detect_gesture(landmarks_pixels)
                    
                    # Handle gestures
                    if gesture == "erase":
                        mode = "Erasing"
                        
                        if current_stroke and current_stroke.is_active:
                            current_stroke.complete()
                            stroke_history.append(current_stroke)
                            current_stroke = None
                        
                        if smoothed_point:
                            cv2.circle(drawing_canvas, smoothed_point, eraser_thickness, (0, 0, 0), -1)
                            draw_cursor(frame, smoothed_point, mode, None)
                    
                    elif gesture == "color_select":
                        mode = "Selecting"
                        
                        if current_stroke and current_stroke.is_active:
                            current_stroke.complete()
                            stroke_history.append(current_stroke)
                            current_stroke = None
                        
                        if smoothed_point:
                            check_color_selection(smoothed_point)
                            draw_cursor(frame, smoothed_point, mode, None)
                    
                    elif pen_state in ["pen_down_start", "pen_down"]:
                        mode = "Writing"
                        
                        if pen_state == "pen_down_start":
                            current_stroke = NaturalStroke(draw_color, pen_thickness)
                            last_rendered_idx[0] = 0
                            print("[STROKE] Started", flush=True)
                        
                        if current_stroke and current_stroke.is_active and smoothed_point:
                            if current_stroke.add_point(smoothed_point):
                                current_stroke.render_realtime(drawing_canvas, last_rendered_idx[0])
                                last_rendered_idx[0] = len(current_stroke.points) - 1
                        
                        if smoothed_point:
                            draw_cursor(frame, smoothed_point, mode, draw_color)
                    
                    else:
                        # Don't complete stroke immediately - wait for timeout
                        if current_stroke and current_stroke.is_active:
                            if current_stroke.should_complete():
                                current_stroke.complete()
                                stroke_history.append(current_stroke)
                                current_stroke = None
                                print("[STROKE] Completed", flush=True)
                else:
                    mode = "Detecting..."
            
            else:
                # CRITICAL: Frame stabilization - use previous landmarks briefly
                if current_time - last_seen_time < frame_stabilization_timeout:
                    use_previous_landmarks = True
                    
                    if previous_landmarks and current_stroke and current_stroke.is_active:
                        # Continue stroke with previous position
                        index_tip = previous_landmarks[INDEX_TIP]
                        motion_filter.add_point(index_tip)
                        smoothed_point = motion_filter.get_smoothed_point()
                        
                        if smoothed_point:
                            if current_stroke.add_point(smoothed_point):
                                current_stroke.render_realtime(drawing_canvas, last_rendered_idx[0])
                                last_rendered_idx[0] = len(current_stroke.points) - 1
                        
                        mode = "Writing (Stabilized)"
                else:
                    # Lost tracking - DON'T reset stroke immediately
                    consecutive_detections = 0
                    
                    # Only complete stroke after long timeout
                    if current_stroke and current_stroke.is_active:
                        if current_stroke.should_complete():
                            current_stroke.complete()
                            stroke_history.append(current_stroke)
                            current_stroke = None
                            print("[STROKE] Completed (timeout)", flush=True)
                    
                    use_previous_landmarks = False
                    mode = "No Hand"
            
            # Merge canvas
            mask = cv2.cvtColor(drawing_canvas, cv2.COLOR_BGR2GRAY)
            mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]
            frame_with_drawing = frame.copy()
            frame_with_drawing = cv2.bitwise_and(frame_with_drawing, frame_with_drawing, 
                                                 mask=cv2.bitwise_not(mask))
            frame_with_drawing = cv2.add(frame_with_drawing, drawing_canvas)
            
            # Calculate FPS
            current_time = time.time()
            fps = 1.0 / (current_time - last_time) if (current_time - last_time) > 0 else 0
            fps_history.append(fps)
            last_time = current_time
            avg_fps = np.mean(list(fps_history))
            
            # Draw UI
            frame_with_drawing = draw_ui(frame_with_drawing, mode, avg_fps)
            
            cv2.imshow("Air Drawing System - Fixed Projection", frame_with_drawing)
            
            frame_timestamp_ms += 17
            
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
    print(f"[ERROR] {e}", flush=True)
finally:
    cap.release()
    cv2.destroyAllWindows()
    print("\n" + "=" * 75)
    print("Air Drawing System closed.")
    print("=" * 75)
