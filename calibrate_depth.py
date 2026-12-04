
import cv2
import csv
import time
import numpy as np

from pathlib import Path

from camera import Camera
from detector import ObjectDetector
from depth_estimation import DepthEstimator


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = next((p for p in (BASE_DIR / "models" / "yolo26n.pt", BASE_DIR / "yolo26n.pt") if p.is_file()), BASE_DIR / "models" / "yolo26n.pt")

OUTPUT_DIR = BASE_DIR / "output"

CSV_PATH = OUTPUT_DIR / "depth_calibration.csv"

CONFIDENCE = 0.35

IMAGE_SIZE = 640

MAX_DEPTH_M = 20.0

DISTANCE_KEYS = {
    ord("1"): 1.0,
    ord("2"): 1.5,
    ord("3"): 2.0,
    ord("4"): 2.5
}


def get_object_depth(depth_map, bbox):

    height, width = depth_map.shape

    x1, y1, x2, y2 = map(int, bbox)

    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))

    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    # Central region of bounding box
    box_width = x2 - x1
    box_height = y2 - y1

    roi = depth_map[
        y1 + int(box_height * 0.25):
        y2 - int(box_height * 0.25),
        x1 + int(box_width * 0.25):
        x2 - int(box_width * 0.25)
    ]

    if roi.size == 0:
        return None

    valid = roi[
        np.isfinite(roi) &
        (roi > 0) &
        (roi <= MAX_DEPTH_M)
    ]

    if len(valid) == 0:
        return None

    return float(np.median(valid))


def save_sample(row):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    file_exists = CSV_PATH.exists()

    with open(
        CSV_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "actual_distance_m",
                "predicted_depth_m",
                "absolute_error_m",
                "relative_error_pct",
                "class_name",
                "track_id",
                "confidence"
            ]
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def main():

    print("=" * 45)
    print("DEPTH CALIBRATION TEST")
    print("=" * 45)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    detector = ObjectDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        image_size=IMAGE_SIZE
    )

    depth_estimator = DepthEstimator()

    camera = Camera(source=0)

    samples = []

    previous_time = time.perf_counter()

    fps = 0.0

    print("\nCalibration instructions:")
    print("1 = Record at 1.0 meter")
    print("2 = Record at 1.5 meters")
    print("3 = Record at 2.0 meters")
    print("4 = Record at 2.5 meters")
    print("Q = Quit")

    print("\nUse ONE chair as the calibration object.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                break

            # YOLO detection and tracking
            annotated_frame, detections = detector.detect(
                frame
            )

            # Depth estimation
            depth_map = depth_estimator.estimate(
                frame
            )

            # Find detected chairs
            candidates = []

            for detection in detections:

                if detection["class_name"] != "chair":
                    continue

                depth = get_object_depth(
                    depth_map,
                    detection["bbox_xyxy"]
                )

                if depth is None:
                    continue

                x1, y1, x2, y2 = detection["bbox_xyxy"]

                area = (
                    (x2 - x1) *
                    (y2 - y1)
                )

                candidates.append(
                    (area, detection, depth)
                )

            # Select largest detected chair
            selected = None

            if candidates:

                selected = max(
                    candidates,
                    key=lambda item: item[0]
                )

            # Display selected chair depth
            if selected is not None:

                _, detection, depth = selected

                x1, y1, x2, y2 = map(
                    int,
                    detection["bbox_xyxy"]
                )

                cv2.putText(
                    annotated_frame,
                    f"Depth: {depth:.2f} m",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

            else:

                cv2.putText(
                    annotated_frame,
                    "No chair detected",
                    (15, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            # FPS
            current_time = time.perf_counter()

            elapsed = current_time - previous_time

            if elapsed > 0:

                instant_fps = 1.0 / elapsed

                fps = (
                    instant_fps if fps == 0
                    else 0.9 * fps + 0.1 * instant_fps
                )

            previous_time = current_time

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
                f"Samples: {len(samples)}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                "Keys: 1=1m  2=1.5m  3=2m  4=2.5m",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "Depth Calibration",
                annotated_frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            # Record measurement
            if key in DISTANCE_KEYS:

                if selected is None:

                    print("No chair detected. Try again.")
                    continue

                actual_distance = DISTANCE_KEYS[key]

                _, detection, predicted_depth = selected

                error = abs(
                    actual_distance - predicted_depth
                )

                relative_error = (
                    error / actual_distance
                ) * 100

                row = {

                    "actual_distance_m": actual_distance,

                    "predicted_depth_m": round(
                        predicted_depth, 3
                    ),

                    "absolute_error_m": round(
                        error, 3
                    ),

                    "relative_error_pct": round(
                        relative_error, 2
                    ),

                    "class_name": detection["class_name"],

                    "track_id": detection["track_id"],

                    "confidence": detection["confidence"]

                }

                samples.append(row)

                save_sample(row)

                print("\nSample recorded:")
                print(row)

    finally:

        camera.release()

        cv2.destroyAllWindows()

    # Calculate results
    print("\n" + "=" * 45)
    print("CALIBRATION RESULTS")
    print("=" * 45)

    if samples:

        errors = [
            row["absolute_error_m"]
            for row in samples
        ]

        mae = float(np.mean(errors))

        print("Total samples:", len(samples))

        print("Mean Absolute Error:", round(mae, 3), "m")

        for distance in sorted(DISTANCE_KEYS.values()):

            group = [
                row for row in samples
                if row["actual_distance_m"] == distance
            ]

            if group:

                average = np.mean([
                    row["predicted_depth_m"]
                    for row in group
                ])

                print(
                    f"Actual: {distance:.1f} m | "
                    f"Predicted average: {average:.2f} m | "
                    f"Samples: {len(group)}"
                )

        print("\nResults saved to:", CSV_PATH)

    else:

        print("No calibration samples recorded.")

    print("\nCalibration finished.")


if __name__ == "__main__":
    main()
