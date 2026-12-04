
import cv2
import time
import torch

from pathlib import Path
from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_CANDIDATES = [
    BASE_DIR / "yolo26n.pt",
    BASE_DIR / "models" / "yolo26n.pt"
]

MODEL_PATH = next(
    (path for path in MODEL_CANDIDATES if path.exists()),
    None
)

IMAGE_SIZE = 640
CONFIDENCE = 0.35

WARMUP_FRAMES = 5
TEST_FRAMES = 30


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 50)
    print("YOLO GPU TEST")
    print("=" * 50)

    # Check CUDA
    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available!"
        )

    print("GPU:", torch.cuda.get_device_name(0))

    # Check model
    if MODEL_PATH is None:

        raise FileNotFoundError(
            "yolo26n.pt was not found."
        )

    print("Model:", MODEL_PATH)

    # Load YOLO
    model = YOLO(str(MODEL_PATH))

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        raise RuntimeError(
            "Cannot open webcam."
        )

    torch.cuda.reset_peak_memory_stats()

    measured_times = []

    total_frames = 0

    print("\nYOLO GPU test started.")

    print("Press Q to stop.")

    try:

        while total_frames < (
            WARMUP_FRAMES + TEST_FRAMES
        ):

            success, frame = cap.read()

            if not success:

                print("Camera read failed.")

                break

            # Synchronize before timing
            torch.cuda.synchronize()

            start_time = time.perf_counter()

            # Force YOLO to use NVIDIA GPU
            results = model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                device=0,
                verbose=False
            )

            torch.cuda.synchronize()

            elapsed = (
                time.perf_counter() - start_time
            ) * 1000

            total_frames += 1

            # Warmup
            if total_frames <= WARMUP_FRAMES:

                print(
                    f"Warmup: {total_frames}/"
                    f"{WARMUP_FRAMES}"
                )

            else:

                measured_times.append(elapsed)

                avg_time = sum(
                    measured_times
                ) / len(measured_times)

                fps = 1000 / avg_time

                print(
                    f"Frame: {len(measured_times)}/"
                    f"{TEST_FRAMES} | "
                    f"Inference: {elapsed:.2f} ms | "
                    f"Average FPS: {fps:.2f}"
                )

            # Display detections
            annotated = results[0].plot()

            cv2.imshow(
                "YOLO Running on RTX 3050",
                annotated
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    finally:

        cap.release()

        cv2.destroyAllWindows()

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n" + "=" * 50)

    print("YOLO GPU TEST REPORT")

    if measured_times:

        avg_time = sum(
            measured_times
        ) / len(measured_times)

        avg_fps = 1000 / avg_time

        print("Measured frames:", len(measured_times))

        print(
            "Average inference time:",
            round(avg_time, 2),
            "ms"
        )

        print(
            "Average inference FPS:",
            round(avg_fps, 2)
        )

    else:

        print("No measured frames.")

    gpu_memory = (
        torch.cuda.max_memory_allocated(0)
        / (1024 * 1024)
    )

    print(
        "GPU memory allocated:",
        round(gpu_memory, 2),
        "MB"
    )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
