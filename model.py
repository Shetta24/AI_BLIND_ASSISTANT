
import cv2
import time
from pathlib import Path
from ultralytics import YOLO

# =====================================
# 1. PROJECT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "yolo26n.pt"

CAMERA_INDEX = 0
CONFIDENCE = 0.35
IMAGE_SIZE = 640

# =====================================
# 2. CHECK MODEL
# =====================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

print("Loading YOLO26n model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")
print("Number of classes:", len(model.names))

# =====================================
# 3. OPEN WEBCAM
# =====================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError(
        "Cannot open webcam. Check camera connection."
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Webcam connected!")
print("Starting real-time object detection...")
print("Press Q to quit.")

# =====================================
# 4. REAL-TIME DETECTION
# =====================================

previous_time = time.perf_counter()

try:

    while True:

        # Read camera frame
        success, frame = cap.read()

        if not success:
            print("Failed to read camera frame.")
            break

        # Run YOLO detection
        results = model.predict(
            source=frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes and labels
        annotated_frame = result.plot()

        # Count detected objects
        object_count = len(result.boxes)

        # Calculate FPS
        current_time = time.perf_counter()

        elapsed = current_time - previous_time

        fps = 1.0 / elapsed if elapsed > 0 else 0

        previous_time = current_time

        # Display information
        cv2.putText(
            annotated_frame,
            f"Objects: {object_count}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Show output
        cv2.imshow(
            "YOLO26n - Live Object Detection",
            annotated_frame
        )

        # Exit using Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Camera released.")
    print("Detection stopped.")
