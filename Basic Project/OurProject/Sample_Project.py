import cv2
import mediapipe as mp
from mediapipe import tasks
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import math
import urllib.request
import os

# Download hand landmarker model if not exists
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand detection model...")
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded successfully!")

# Initialize MediaPipe Hand Landmarker
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # Width
cap.set(4, 720)   # Height

# Drawing variables
drawing_mode = False
prev_x, prev_y = 0, 0
canvas = None
image_opened = False
hologram_image = None

# Shape drawing variables
shapes_list = []  # List to store all created shapes
current_shape_index = 0  # Cycle through different shapes
shape_types = ['square', 'triangle', 'circle', 'pentagon', 'hexagon']
shape_colors = [
    (0, 255, 255),  # Cyan
    (255, 0, 255),  # Magenta
    (255, 255, 0),  # Yellow
    (0, 255, 0),    # Green
    (255, 128, 0)   # Orange
]

# Gesture states
gesture_cooldown = 0
COOLDOWN_FRAMES = 15

def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two points"""
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def detect_gesture(hand_landmarks, img_shape):
    """Detect if hand is open (fist expanded) or closed"""
    h, w, _ = img_shape
    
    # Get finger tips and base positions
    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]
    middle_tip = hand_landmarks[12]
    ring_tip = hand_landmarks[16]
    pinky_tip = hand_landmarks[20]
    
    # Get palm base (wrist)
    wrist = hand_landmarks[0]
    
    # Calculate distances from wrist to each fingertip
    fingers_extended = []
    tips = [index_tip, middle_tip, ring_tip, pinky_tip]
    
    for tip in tips:
        dist = calculate_distance(
            (tip.x * w, tip.y * h),
            (wrist.x * w, wrist.y * h)
        )
        # If distance is large, finger is extended
        fingers_extended.append(dist > 150)
    
    # Open hand: 3 or more fingers extended
    if sum(fingers_extended) >= 3:
        return "OPEN"
    # Closed fist: 0 or 1 fingers extended
    elif sum(fingers_extended) <= 1:
        return "CLOSED"
    else:
        return "DRAWING"

def draw_hand_landmarks(frame, hand_landmarks):
    """Draw hand landmarks on frame"""
    h, w, _ = frame.shape
    
    # Define connections between landmarks
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (5, 9), (9, 13), (13, 17)  # Palm
    ]
    
    # Draw connections
    for connection in connections:
        start_idx, end_idx = connection
        start_point = hand_landmarks[start_idx]
        end_point = hand_landmarks[end_idx]
        
        start_x, start_y = int(start_point.x * w), int(start_point.y * h)
        end_x, end_y = int(end_point.x * w), int(end_point.y * h)
        
        cv2.line(frame, (start_x, start_y), (end_x, end_y), (0, 255, 255), 2)
    
    # Draw landmarks
    for landmark in hand_landmarks:
        x, y = int(landmark.x * w), int(landmark.y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

def create_shape(shape_type, center_x, center_y, size=80):
    """Create a shape with given type at specified position"""
    return {
        'type': shape_type,
        'center': (center_x, center_y),
        'size': size
    }

def draw_shape(frame, shape, color, thickness=3):
    """Draw a shape on the frame"""
    shape_type = shape['type']
    cx, cy = shape['center']
    size = shape['size']
    
    if shape_type == 'square':
        # Draw square
        pt1 = (cx - size//2, cy - size//2)
        pt2 = (cx + size//2, cy + size//2)
        cv2.rectangle(frame, pt1, pt2, color, thickness)
        # Add label
        cv2.putText(frame, "SQUARE", (cx - 30, cy - size//2 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    elif shape_type == 'triangle':
        # Draw triangle (equilateral)
        pt1 = (cx, cy - size//2)  # Top
        pt2 = (cx - size//2, cy + size//2)  # Bottom left
        pt3 = (cx + size//2, cy + size//2)  # Bottom right
        triangle = np.array([pt1, pt2, pt3], np.int32)
        cv2.polylines(frame, [triangle], True, color, thickness)
        cv2.putText(frame, "TRIANGLE", (cx - 35, cy - size//2 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    elif shape_type == 'circle':
        # Draw circle
        cv2.circle(frame, (cx, cy), size//2, color, thickness)
        cv2.putText(frame, "CIRCLE", (cx - 30, cy - size//2 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    elif shape_type == 'pentagon':
        # Draw pentagon (5 sides)
        angles = np.linspace(0, 2*np.pi, 6)
        points = []
        for angle in angles[:-1]:
            x = int(cx + size//2 * np.cos(angle - np.pi/2))
            y = int(cy + size//2 * np.sin(angle - np.pi/2))
            points.append([x, y])
        pentagon = np.array(points, np.int32)
        cv2.polylines(frame, [pentagon], True, color, thickness)
        cv2.putText(frame, "PENTAGON", (cx - 35, cy - size//2 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    elif shape_type == 'hexagon':
        # Draw hexagon (6 sides)
        angles = np.linspace(0, 2*np.pi, 7)
        points = []
        for angle in angles[:-1]:
            x = int(cx + size//2 * np.cos(angle))
            y = int(cy + size//2 * np.sin(angle))
            points.append([x, y])
        hexagon = np.array(points, np.int32)
        cv2.polylines(frame, [hexagon], True, color, thickness)
        cv2.putText(frame, "HEXAGON", (cx - 35, cy - size//2 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def load_hologram_image():
    """Create a sample hologram-style image"""
    # Create a futuristic hologram effect
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Draw circles
    cv2.circle(img, (300, 200), 150, (0, 255, 255), 2)
    cv2.circle(img, (300, 200), 100, (0, 200, 255), 2)
    cv2.circle(img, (300, 200), 50, (0, 150, 255), 2)
    
    # Draw grid lines
    for i in range(0, 600, 50):
        cv2.line(img, (i, 0), (i, 400), (0, 255, 255), 1)
    for i in range(0, 400, 50):
        cv2.line(img, (0, i), (600, i), (0, 255, 255), 1)
    
    # Add text
    cv2.putText(img, "JARVIS INTERFACE", (150, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.putText(img, "HOLOGRAM ACTIVATED", (160, 380), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    return img

print("=" * 60)
print("JARVIS-STYLE HAND GESTURE CONTROL - SHAPE CREATOR")
print("=" * 60)
print("\nCONTROLS:")
print("  🖐️  OPEN HAND (expand fist)  → Create Shape (cycles through types)")
print("  ✊  CLOSED FIST              → Delete last shape")
print("  ✌️  2 FINGERS (index+middle) → Draw on screen")
print("  'C' Key                     → Clear all shapes & canvas")
print("  'X' or ESC                  → Exit")
print("\nSHAPES: Square → Triangle → Circle → Pentagon → Hexagon")
print("=" * 60)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame")
        break
    
    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    # Initialize canvas if needed
    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Convert to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Detect hands
    results = detector.detect(mp_image)
    
    gesture_text = "No hand detected"
    
    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            # Draw hand landmarks
            draw_hand_landmarks(frame, hand_landmarks)
            
            # Get hand center (palm) position
            palm_center = hand_landmarks[9]  # Middle finger base
            palm_x, palm_y = int(palm_center.x * w), int(palm_center.y * h)
            
            # Get index finger tip position for drawing
            index_tip = hand_landmarks[8]
            index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)
            
            # Detect gesture
            gesture = detect_gesture(hand_landmarks, frame.shape)
            gesture_text = f"Gesture: {gesture}"
            
            # Handle gesture cooldown
            if gesture_cooldown > 0:
                gesture_cooldown -= 1
            
            # OPEN HAND - Create a shape
            if gesture == "OPEN" and gesture_cooldown == 0:
                shape_type = shape_types[current_shape_index]
                new_shape = create_shape(shape_type, palm_x, palm_y)
                shapes_list.append({
                    'shape': new_shape,
                    'color': shape_colors[current_shape_index]
                })
                gesture_cooldown = COOLDOWN_FRAMES
                print(f"🖐️  Created {shape_type.upper()} at ({palm_x}, {palm_y})")
                
                # Cycle to next shape type
                current_shape_index = (current_shape_index + 1) % len(shape_types)
            
            # CLOSED FIST - Delete last shape
            elif gesture == "CLOSED" and gesture_cooldown == 0:
                if shapes_list:
                    removed_shape = shapes_list.pop()
                    gesture_cooldown = COOLDOWN_FRAMES
                    print(f"✊  Deleted {removed_shape['shape']['type'].upper()}")
                else:
                    print("✊  No shapes to delete!")
                    gesture_cooldown = COOLDOWN_FRAMES
            
            # DRAWING MODE - Draw with finger
            elif gesture == "DRAWING":
                cv2.circle(frame, (index_x, index_y), 10, (255, 0, 255), -1)
                if prev_x != 0 and prev_y != 0:
                    # Draw line on canvas
                    cv2.line(canvas, (prev_x, prev_y), (index_x, index_y), 
                            (0, 255, 255), 5)
                prev_x, prev_y = index_x, index_y
            else:
                prev_x, prev_y = 0, 0
    else:
        prev_x, prev_y = 0, 0
    
    # Merge canvas with frame
    frame = cv2.addWeighted(frame, 1, canvas, 0.7, 0)
    
    # Draw all created shapes
    for shape_data in shapes_list:
        draw_shape(frame, shape_data['shape'], shape_data['color'])
    
    # Display status
    cv2.putText(frame, gesture_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show next shape to be created
    next_shape = shape_types[current_shape_index]
    next_color = shape_colors[current_shape_index]
    cv2.putText(frame, f"Next Shape: {next_shape.upper()}", (10, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, next_color, 2)
    
    # Show shape count
    cv2.putText(frame, f"Shapes Created: {len(shapes_list)}", (10, 110), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    cv2.putText(frame, "Press 'C' to clear | 'X' to exit", (10, h - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Display the frame
    cv2.imshow('JARVIS Shape Creator', frame)
    
    # Handle key presses
    key = cv2.waitKey(1) & 0xFF
    if key == ord('x') or key == ord('X') or key == 27:  # ESC
        break
    elif key == ord('c') or key == ord('C'):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        shapes_list = []
        current_shape_index = 0
        print("🧹 Canvas and all shapes cleared!")

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("\n👋 JARVIS system shutting down...")
