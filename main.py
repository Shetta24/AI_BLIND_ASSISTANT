
import cv2
import time

from pathlib import Path

from camera import Camera
from detector import ObjectDetector


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "yolo26n.pt"

CAMERA_INDEX = 0

CONFIDENCE = 0.35

IMAGE_SIZE = 640


# ==========================================
# 2. MAIN APPLICATION
# ==========================================

def main():

    print("=" * 45)
    print("ASSISTIVE COMPUTER VISION SYSTEM")
    print("=" * 45)

    # Check model file
    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    # Initialize YOLO detector
    detector = ObjectDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        image_size=IMAGE_SIZE
    )

    # Initialize camera
    camera = Camera(
        source=CAMERA_INDEX,
        width=640,
        height=480
    )

    print("\nSystem started successfully!")
    print("Press Q to exit.")

    # FPS calculation
    previous_time = time.perf_counter()

    fps = 0.0

    frame_count = 0

    try:

        # ==================================
        # 3. REAL-TIME PROCESSING LOOP
        # ==================================

        while True:

            # Read camera frame
            success, frame = camera.read()

            if not success:

                print("Failed to capture frame.")

                break

            frame_count += 1

            # Run YOLO detection
            annotated_frame, detections = detector.detect(frame)

            # Calculate FPS
            current_time = time.perf_counter()

            elapsed = current_time - previous_time

            if elapsed > 0:

                instant_fps = 1.0 / elapsed

                if fps == 0:

                    fps = instant_fps

                else:

                    fps = 0.9 * fps + 0.1 * instant_fps

            previous_time = current_time

            # Display object count
            cv2.putText(
                annotated_frame,
                f"Objects: {len(detections)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display FPS
            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display frame counter
            cv2.putText(
                annotated_frame,
                f"Frame: {frame_count}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Show detection window
            cv2.imshow(
                "Assistive Computer Vision - YOLO26n",
                annotated_frame
            )

            # Press Q to exit
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                print("Stopping system...")

                break

    finally:

        # Release camera
        camera.release()

        # Close OpenCV windows
        cv2.destroyAllWindows()

        print("\n" + "=" * 45)
        print("SYSTEM STOPPED")
        print("Total Frames:", frame_count)
        print("Final FPS:", round(fps, 2))
        print("=" * 45)




if __name__ == "__main__":

    main()
