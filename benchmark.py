
import cv2
import csv
import json
import time
import torch
import psutil
import numpy as np

from pathlib import Path
from datetime import datetime, timezone

from camera import Camera
from detector import ObjectDetector
from depth_estimation import DepthEstimator
from risk_assessment import RiskAssessment


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = next((p for p in (BASE_DIR / "models" / "yolo26n.pt", BASE_DIR / "yolo26n.pt") if p.is_file()), BASE_DIR / "models" / "yolo26n.pt")

OUTPUT_DIR = BASE_DIR / "output"

WARMUP_FRAMES = 10
TARGET_FRAMES = 100

CONFIDENCE = 0.35
IMAGE_SIZE = 640


# ==========================================
# DEPTH EXTRACTION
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
        (roi > 0)
    ]

    if valid.size == 0:
        return None

    return float(np.median(valid))


# ==========================================
# GPU SYNCHRONIZATION
# ==========================================

def sync_gpu():

    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ==========================================
# SAVE RESULTS
# ==========================================

def save_results(records, summary):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = OUTPUT_DIR / "performance_benchmark.csv"

    json_path = OUTPUT_DIR / "performance_benchmark.json"

    # Save CSV
    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    # Save JSON
    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\nFiles successfully saved!")

    print("CSV:", csv_path)

    print("JSON:", json_path)


# ==========================================
# MAIN BENCHMARK
# ==========================================

def main():

    print("=" * 50)
    print("COMPUTER VISION BENCHMARK")
    print("=" * 50)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    # Initialize YOLO
    print("\nLoading YOLO...")

    detector = ObjectDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        image_size=IMAGE_SIZE
    )

    # Initialize Depth
    print("\nLoading Depth Model...")

    depth_estimator = DepthEstimator()

    # Initialize Risk
    print("\nLoading Risk Assessment...")

    risk_assessor = RiskAssessment()

    # Initialize Camera
    print("\nOpening Camera...")

    camera = Camera(source=0)

    # Hardware information
    cuda_available = torch.cuda.is_available()

    if cuda_available:

        gpu_name = torch.cuda.get_device_name(0)

        torch.cuda.reset_peak_memory_stats()

    else:

        gpu_name = "Not available"

    process = psutil.Process()

    process.cpu_percent(interval=None)

    # Measurement variables
    records = []

    total_frames = 0

    print("\nInitialization completed!")

    print("GPU:", gpu_name)

    print("Depth device:", depth_estimator.device)

    print("Warmup:", WARMUP_FRAMES)

    print("Target frames:", TARGET_FRAMES)

    print("\nStarting benchmark...")

    try:

        while len(records) < TARGET_FRAMES:

            loop_start = time.perf_counter()

            # ------------------------------
            # CAMERA
            # ------------------------------

            capture_start = time.perf_counter()

            success, frame = camera.read()

            capture_ms = (
                time.perf_counter() - capture_start
            ) * 1000

            if not success:
                print("Camera read failed.")
                break

            total_frames += 1

            frame_height, frame_width = frame.shape[:2]

            # ------------------------------
            # YOLO
            # ------------------------------

            sync_gpu()

            yolo_start = time.perf_counter()

            annotated_frame, detections = detector.detect(
                frame
            )

            sync_gpu()

            yolo_ms = (
                time.perf_counter() - yolo_start
            ) * 1000

            # ------------------------------
            # DEPTH
            # ------------------------------

            sync_gpu()

            depth_start = time.perf_counter()

            depth_map = depth_estimator.estimate(
                frame
            )

            sync_gpu()

            depth_ms = (
                time.perf_counter() - depth_start
            ) * 1000

            # ------------------------------
            # RISK ASSESSMENT
            # ------------------------------

            risk_start = time.perf_counter()

            for detection in detections:

                depth = estimate_object_depth(
                    depth_map,
                    detection["bbox_xyxy"]
                )

                detection["depth_estimate_m"] = (
                    round(depth, 2)
                    if depth is not None
                    else None
                )

                detection["distance_m"] = None

                detection["distance_status"] = (
                    "UNVALIDATED"
                    if depth is not None
                    else "UNAVAILABLE"
                )

                assessment = risk_assessor.assess(
                    detection=detection,
                    frame_width=frame_width,
                    frame_height=frame_height
                )

                detection.update(assessment)

            risk_ms = (
                time.perf_counter() - risk_start
            ) * 1000

            # ------------------------------
            # PERFORMANCE CALCULATIONS
            # ------------------------------

            processing_ms = (
                yolo_ms + depth_ms + risk_ms
            )

            processing_fps = (
                1000 / processing_ms
                if processing_ms > 0
                else 0
            )

            # ------------------------------
            # DISPLAY
            # ------------------------------

            cv2.putText(
                annotated_frame,
                f"Processing FPS: {processing_fps:.1f}",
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

            depth_visual = depth_estimator.visualize(
                depth_map
            )

            cv2.imshow(
                "Performance Benchmark",
                annotated_frame
            )

            cv2.imshow(
                "Depth Map",
                depth_visual
            )

            key = cv2.waitKey(1) & 0xFF

            # ------------------------------
            # END TO END TIMING
            # ------------------------------

            loop_ms = (
                time.perf_counter() - loop_start
            ) * 1000

            end_to_end_fps = (
                1000 / loop_ms
                if loop_ms > 0
                else 0
            )

            # ------------------------------
            # WARMUP
            # ------------------------------

            if total_frames <= WARMUP_FRAMES:

                print(
                    f"Warmup: {total_frames}/"
                    f"{WARMUP_FRAMES}"
                )

            else:

                # CPU and RAM
                cpu_percent = process.cpu_percent(
                    interval=None
                )

                ram_mb = (
                    process.memory_info().rss
                    / (1024 * 1024)
                )

                # GPU memory
                if cuda_available:

                    gpu_memory = (
                        torch.cuda.memory_allocated(0)
                        / (1024 * 1024)
                    )

                else:

                    gpu_memory = None

                record = {

                    "frame_id": total_frames,

                    "capture_ms": round(capture_ms, 2),

                    "yolo_ms": round(yolo_ms, 2),

                    "depth_ms": round(depth_ms, 2),

                    "risk_ms": round(risk_ms, 2),

                    "processing_ms": round(
                        processing_ms, 2
                    ),

                    "processing_fps": round(
                        processing_fps, 2
                    ),

                    "loop_ms": round(loop_ms, 2),

                    "end_to_end_fps": round(
                        end_to_end_fps, 2
                    ),

                    "cpu_percent": round(
                        cpu_percent, 2
                    ),

                    "ram_mb": round(ram_mb, 2),

                    "gpu_memory_mb": (
                        round(gpu_memory, 2)
                        if gpu_memory is not None
                        else None
                    )

                }

                records.append(record)

                print(
                    f"Frame {len(records)}/{TARGET_FRAMES} | "
                    f"Processing FPS: {processing_fps:.2f} | "
                    f"End-to-End FPS: {end_to_end_fps:.2f}"
                )

            if key == ord("q"):
                print("Benchmark stopped manually.")
                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

    # ======================================
    # GENERATE REPORT
    # ======================================

    if not records:

        print("No benchmark data collected.")

        return

    def average(field):

        return round(
            float(np.mean([
                row[field] for row in records
            ])),
            3
        )

    def percentile(field, value):

        return round(
            float(np.percentile([
                row[field] for row in records
            ], value)),
            3
        )

    processing_mean = average("processing_ms")

    loop_mean = average("loop_ms")

    summary = {

        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": "YOLO26n",

        "depth_model": "Depth Anything V2 Metric Indoor Small",

        "measured_frames": len(records),

        "warmup_frames": min(
            total_frames,
            WARMUP_FRAMES
        ),

        "gpu_name": gpu_name,

        "cuda_available": cuda_available,

        "depth_device": str(depth_estimator.device),

        "average_capture_ms": average("capture_ms"),

        "average_yolo_ms": average("yolo_ms"),

        "average_depth_ms": average("depth_ms"),

        "average_risk_ms": average("risk_ms"),

        "average_processing_ms": processing_mean,

        "p95_processing_ms": percentile(
            "processing_ms", 95
        ),

        "average_processing_fps": round(
            1000 / processing_mean, 2
        ) if processing_mean > 0 else 0,

        "average_end_to_end_fps": round(
            1000 / loop_mean, 2
        ) if loop_mean > 0 else 0,

        "average_cpu_percent": average("cpu_percent"),

        "peak_ram_mb": round(
            max(row["ram_mb"] for row in records), 2
        ),

        "peak_gpu_memory_mb": (
            round(
                torch.cuda.max_memory_allocated(0)
                / (1024 * 1024),
                2
            )
            if cuda_available
            else None
        )

    }

    # Print final report
    print("\n")
    print("=" * 50)
    print("FINAL PERFORMANCE REPORT")
    print("=" * 50)

    for key, value in summary.items():
        print(f"{key}: {value}")

    # Save files
    save_results(records, summary)

    print("\nBENCHMARK COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":

    main()
