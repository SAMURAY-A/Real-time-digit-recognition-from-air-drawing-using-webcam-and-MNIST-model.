"""
air_draw.py – Real-time Air Digit Drawing & Recognition
Uses MediaPipe Tasks API (modern) for hand landmark detection
and a trained MNIST CNN for digit prediction.
"""

import cv2
import numpy as np
import os

# Suppress TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow import keras

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

# ── Configuration ───────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "mnist_model.h5")
HAND_MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")

# ── Validate files exist ───────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: MNIST model not found at {MODEL_PATH}")
    print("Please run: ./.venv/bin/python train_model.py")
    exit(1)

if not os.path.exists(HAND_MODEL_PATH):
    print(f"ERROR: Hand landmarker model not found at {HAND_MODEL_PATH}")
    print("Download it with:")
    print("  curl -o hand_landmarker.task -L https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    exit(1)

# ── Load MNIST model ───────────────────────────────────────────────────────
print("Loading MNIST model...")
mnist_model = keras.models.load_model(MODEL_PATH)
print("  ✓ MNIST model loaded")

# ── Setup MediaPipe Hand Landmarker (Tasks API) ────────────────────────────
print("Initializing Hand Landmarker...")

# We'll store the latest detection result here (used in LIVE_STREAM mode)
latest_result = [None]
latest_timestamp = [0]


def on_result(result, output_image, timestamp_ms):
    """Callback for async hand landmark detection."""
    latest_result[0] = result
    latest_timestamp[0] = timestamp_ms


options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
    running_mode=RunningMode.LIVE_STREAM,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=on_result,
)

landmarker = HandLandmarker.create_from_options(options)
print("  ✓ Hand Landmarker initialized")

# ── Video capture ──────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ── Drawing state ──────────────────────────────────────────────────────────
canvas = np.zeros((h, w), dtype=np.uint8)
prev_x, prev_y = 0, 0
prediction_text = ""
confidence_val = 0.0
frame_count = 0

print(f"\n{'='*50}")
print("  Air Draw Digit Recognizer – RUNNING")
print(f"{'='*50}")
print(f"  Resolution : {w}x{h}")
print(f"  Controls:")
print(f"    Index Finger → Draw in the air")
print(f"    'c'          → Clear canvas")
print(f"    'q'          → Quit")
print(f"{'='*50}\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)
    frame_count += 1

    # Convert BGR → RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Send frame for async detection
    timestamp_ms = int(frame_count * (1000 / 30))  # approximate 30fps timestamps
    landmarker.detect_async(mp_image, timestamp_ms)

    # Process the latest detection result
    curr_x, curr_y = 0, 0
    result = latest_result[0]

    if result and result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            # Landmark 8 = Index Finger Tip
            tip = hand_landmarks[8]
            curr_x = int(tip.x * w)
            curr_y = int(tip.y * h)

            # Draw a green circle at the fingertip
            cv2.circle(frame, (curr_x, curr_y), 10, (0, 255, 0), -1)

            # Draw all landmarks as small dots
            for lm in hand_landmarks:
                lx, ly = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (lx, ly), 3, (255, 200, 0), -1)

            # Connect landmarks with lines for visualization
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
                (0, 5), (5, 6), (6, 7), (7, 8),        # Index
                (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
                (0, 13), (13, 14), (14, 15), (15, 16), # Ring
                (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
                (5, 9), (9, 13), (13, 17),              # Palm
            ]
            for start_idx, end_idx in connections:
                pt1 = (int(hand_landmarks[start_idx].x * w), int(hand_landmarks[start_idx].y * h))
                pt2 = (int(hand_landmarks[end_idx].x * w), int(hand_landmarks[end_idx].y * h))
                cv2.line(frame, pt1, pt2, (0, 180, 0), 2)

            # Drawing on canvas
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = curr_x, curr_y

            cv2.line(canvas, (prev_x, prev_y), (curr_x, curr_y), 255, 15)
            prev_x, prev_y = curr_x, curr_y
    else:
        # Reset position when no hand is detected
        prev_x, prev_y = 0, 0

    # ── Prediction ──────────────────────────────────────────────────────
    coords = np.column_stack(np.where(canvas > 0))

    if coords.size > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        # Add padding
        padding = 30
        y_min = max(0, y_min - padding)
        x_min = max(0, x_min - padding)
        y_max = min(h, y_max + padding)
        x_max = min(w, x_max + padding)

        # Make it square (like MNIST)
        cx = (x_min + x_max) // 2
        cy = (y_min + y_max) // 2
        side = max(x_max - x_min, y_max - y_min)
        half = side // 2 + 10

        sq_x_min = max(0, cx - half)
        sq_x_max = min(w, cx + half)
        sq_y_min = max(0, cy - half)
        sq_y_max = min(h, cy + half)

        drawn_digit = canvas[sq_y_min:sq_y_max, sq_x_min:sq_x_max]

        if drawn_digit.size > 0 and drawn_digit.shape[0] > 5 and drawn_digit.shape[1] > 5:
            resized = cv2.resize(drawn_digit, (28, 28), interpolation=cv2.INTER_AREA)
            input_data = resized.astype("float32") / 255.0
            input_data = input_data.reshape(1, 28, 28, 1)

            preds = mnist_model.predict(input_data, verbose=0)
            digit = np.argmax(preds)
            confidence_val = float(np.max(preds))
            prediction_text = str(digit)

            # Draw ROI rectangle on frame
            cv2.rectangle(frame, (sq_x_min, sq_y_min), (sq_x_max, sq_y_max), (255, 255, 0), 2)

    # ── HUD Overlay ─────────────────────────────────────────────────────
    # Semi-transparent background for text
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (380, 100), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    if prediction_text:
        color = (0, 255, 0) if confidence_val > 0.7 else (0, 255, 255)
        cv2.putText(frame, f"Digit: {prediction_text}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.putText(frame, f"Confidence: {confidence_val:.1%}", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    else:
        cv2.putText(frame, "Draw a digit...", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 150, 150), 2)

    # Draw blue trail on the video frame
    frame[canvas > 0] = [255, 100, 0]

    # Bottom instructions
    cv2.putText(frame, "'C' = Clear | 'Q' = Quit", (w - 280, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    # ── Display ─────────────────────────────────────────────────────────
    cv2.imshow("Air Draw - Digit Recognizer", frame)
    cv2.imshow("Canvas", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros((h, w), dtype=np.uint8)
        prediction_text = ""
        confidence_val = 0.0

# ── Cleanup ─────────────────────────────────────────────────────────────────
landmarker.close()
cap.release()
cv2.destroyAllWindows()
print("\n  ✅ Air Draw closed. Goodbye!")
