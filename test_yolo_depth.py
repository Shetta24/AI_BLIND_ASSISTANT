
import cv2
import time
import numpy as np

from pathlib import Path

from camera import Camera
from detector import ObjectDetector
from depth_estimation import DepthEstimator
from output_handler import OutputHandler
from risk_assessment import RiskAssessment


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "yolo26n.pt"

OUTPUT_DIR = BASE_DIR / "output"

CONFIDENCE = 0.35

IMAGE_SIZE = 640

JSON_UPDATE_INTERVAL = 1.0


# ==========================================
# 2. OBJECT DEPTH EXTRACTION
# ==========================================

def estimate_object_depth(depth_map, bbox):

    height, width = depth_map.shape

    x1, y1, x2, y2 = map(int, bbox)

    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))

    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    box_width = x2 - x1
    box_height = y2 - y1

    # Central 50% of bounding box

    inner_x1 = x1 + int(box_width * 0.25)
    inner_x2 = x2 - int(box_width * 0.25)

    inner_y1 = y1 + int(box_height * 0.25)
    inner_y2 = y2 - int(box_height * 0.25)

    roi = depth_map[
        inner_y1:inner_y2,
        inner_x1:inner_x2
    ]

    if roi.size == 0:
        return None

    valid_depths = roi[
        np.isfinite(roi) &
        (roi > 0)
    ]

    if valid_depths.size == 0:
        return None

    return float(
        np.median(valid_depths)
    )


# ==========================================
# 3. MAIN APPLICATION
# ==========================================

def main():

    print("=" * 55)
    print("ASSISTIVE COMPUTER VISION SYSTEM")
    print("YOLO + TRACKING + DEPTH + RISK + JSON")
    print("=" * 55)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    # Initialize YOLO
    detector = ObjectDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        image_size=IMAGE_SIZE
    )

    # Initialize Depth Model
    depth_estimator = DepthEstimator()

    # Initialize Risk Assessment
    risk_assessor = RiskAssessment()

    # Initialize Camera
    camera = Camera(source=0)

    # Initialize JSON Output
    output_handler = OutputHandler(
        OUTPUT_DIR
    )

    print("\nAll modules initialized successfully!")

    print(
        "JSON output:",
        output_handler.get_output_path()
    )

    print("\nPress Q to exit.")

    # ======================================
    # 4. PERFORMANCE VARIABLES
    # ======================================

    previous_time = time.perf_counter()

    last_json_write = 0.0

    fps = 0.0

    frame_count = 0

    last_payload = None

    try:

        # ==================================
        # 5. REAL-TIME PROCESSING LOOP
        # ==================================

        while True:

            # Read camera frame
            success, frame = camera.read()

            if not success:

                print("Camera frame unavailable")

                break

            frame_count += 1

            frame_height, frame_width = frame.shape[:2]

            # --------------------------------
            # YOLO + ByteTrack + Direction
            # --------------------------------

            annotated_frame, detections = detector.detect(
                frame
            )

            # --------------------------------
            # Depth Estimation
            # --------------------------------

            depth_map = depth_estimator.estimate(
                frame
            )

            # --------------------------------
            # Object-Level Depth + Risk
            # --------------------------------

            for detection in detections:

                bbox = detection["bbox_xyxy"]

                depth = estimate_object_depth(
                    depth_map,
                    bbox
                )

                if depth is not None:

                    detection["depth_estimate_m"] = round(
                        depth,
                        2
                    )

                    detection["distance_status"] = (
                        "UNVALIDATED"
                    )

                else:

                    detection["depth_estimate_m"] = None

                    detection["distance_status"] = (
                        "UNAVAILABLE"
                    )

                # Never publish unvalidated distance
                detection["distance_m"] = None

                # --------------------------------
                # Risk Assessment
                # --------------------------------

                assessment = risk_assessor.assess(
                    detection=detection,
                    frame_width=frame_width,
                    frame_height=frame_height
                )

                detection.update(assessment)

                # --------------------------------
                # Display attention priority
                # --------------------------------

                x1, y1, x2, y2 = map(
                    int,
                    bbox
                )

                priority = detection[
                    "attention_priority"
                ]

                if priority == "HIGH":
                    display_color = (0, 0, 255)

                elif priority == "MEDIUM":
                    display_color = (0, 165, 255)

                elif priority == "LOW":
                    display_color = (0, 255, 0)

                else:
                    display_color = (180, 180, 180)

                label = f"ATTENTION: {priority}"

                label_y = (
                    y1 - 10
                    if y1 > 25
                    else y1 + 20
                )

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    display_color,
                    2
                )

            # --------------------------------
            # FPS Calculation
            # --------------------------------

            current_time = time.perf_counter()

            elapsed = current_time - previous_time

            if elapsed > 0:

                instant_fps = 1.0 / elapsed

                if fps == 0:

                    fps = instant_fps

                else:

                    fps = (
                        0.9 * fps +
                        0.1 * instant_fps
                    )

            previous_time = current_time

            # --------------------------------
            # JSON Output
            # --------------------------------

            if (
                current_time - last_json_write
                >= JSON_UPDATE_INTERVAL
            ):

                payload = output_handler.build_payload(
                    frame_id=frame_count,
                    detections=detections,
                    fps=fps
                )

                output_handler.save_json(
                    payload
                )

                last_payload = payload

                last_json_write = current_time

            # --------------------------------
            # Display Information
            # --------------------------------

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Objects: {len(detections)}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Frame: {frame_count}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # --------------------------------
            # Depth Visualization
            # --------------------------------

            depth_visual = depth_estimator.visualize(
                depth_map
            )

            cv2.imshow(
                "YOLO + Depth + Risk Assessment",
                annotated_frame
            )

            cv2.imshow(
                "Depth Map",
                depth_visual
            )

            # --------------------------------
            # Keyboard Control
            # --------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                print("\nStopping system...")

                break

    finally:

        # Save final output if available
        if last_payload is not None:

            output_handler.save_json(
                last_payload
            )

        camera.release()

        cv2.destroyAllWindows()

        print("\n" + "=" * 55)
        print("SYSTEM STOPPED")
        print("Total Frames:", frame_count)
        print("Final FPS:", round(fps, 2))

        print(
            "JSON File:",
            output_handler.get_output_path()
        )

        print("=" * 55)


# ==========================================
# 6. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
