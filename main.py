from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import torch

from api_server import LatestResultStore, start_api_server
from camera import Camera
from depth_estimation import DepthEstimator
from depth_utils import estimate_object_depth
from detector import ObjectDetector
from output_handler import OutputHandler
from risk_assessment import RiskAssessment


BASE_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Blind Assistant - unified Computer Vision runtime"
    )
    parser.add_argument("--model", default=None, help="Path to yolo26n.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="auto", help="auto, cpu, or 0")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--no-json", action="store_true")
    parser.add_argument("--no-api", action="store_true")
    parser.add_argument("--api-host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--output-dir", default=str(BASE_DIR / "output"))
    parser.add_argument("--json-interval", type=float, default=0.5)
    return parser.parse_args()


def find_model(explicit_path: str | None) -> Path:
    candidates = (
        [Path(explicit_path).expanduser().resolve()]
        if explicit_path else
        [BASE_DIR / "models" / "yolo26n.pt", BASE_DIR / "yolo26n.pt"]
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "YOLO weights not found. Put yolo26n.pt in models/ or project root, "
        "or pass --model PATH. Searched: " + ", ".join(map(str, candidates))
    )


def select_device(requested: str) -> str:
    if requested.lower() == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested.lower() in {"cuda", "cuda:0"}:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable in PyTorch. Install a CUDA-enabled "
                "PyTorch build or use --device cpu."
            )
        return "0"
    return requested


def make_payload(frame_id: int, detections: list[dict[str, Any]],
                 fps: float, device: str, depth_enabled: bool) -> dict[str, Any]:
    objects = []
    for detection in detections:
        item = dict(detection)
        depth = item.get("depth_estimate_m")
        item["depth_estimate_m"] = (
            round(float(depth), 3) if depth is not None else None
        )
        # Physical distance is deliberately not asserted until validated
        # against ground-truth measurements for the actual camera setup.
        item["distance_m"] = None
        item["distance_status"] = (
            "UNVALIDATED_MODEL_ESTIMATE" if depth is not None
            else ("UNAVAILABLE" if depth_enabled else "DEPTH_DISABLED")
        )
        objects.append(item)

    return {
        "schema_version": "1.2",
        "frame_id": int(frame_id),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "opencv_camera",
        "runtime": {
            "device": device,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None,
            "depth_enabled": depth_enabled,
        },
        "fps": round(float(fps), 2),
        "object_count": len(objects),
        "objects": objects,
    }


def main():
    args = parse_args()
    if not 0 < args.confidence < 1:
        raise ValueError("--confidence must be between 0 and 1")
    if args.json_interval < 0:
        raise ValueError("--json-interval cannot be negative")

    model_path = find_model(args.model)
    device = select_device(args.device)
    output_dir = Path(args.output_dir).expanduser().resolve()

    print("=" * 58)
    print("AI BLIND ASSISTANT - COMPUTER VISION")
    print(f"YOLO model: {model_path}")
    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    detector = ObjectDetector(
        model_path=model_path,
        confidence=args.confidence,
        image_size=args.image_size,
        device=device,
    )
    depth_estimator = None if args.no_depth else DepthEstimator(device=device)
    if depth_estimator is not None:
        print(f"Depth device: {depth_estimator.device}")

    risk_assessor = RiskAssessment()
    camera = Camera(source=args.camera, width=640, height=480)
    output_handler = None if args.no_json else OutputHandler(output_dir)

    store = LatestResultStore()
    api_server = None
    if not args.no_api:
        api_server, _api_thread = start_api_server(
            store, host=args.api_host, port=args.api_port
        )
        print(f"REST API: http://{args.api_host}:{args.api_port}/docs")

    store.set_status(
        "running",
        device=device,
        cuda_available=torch.cuda.is_available(),
        gpu_name=torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else None,
        depth_enabled=depth_estimator is not None,
        model=str(model_path),
    )

    frame_count = 0
    fps = 0.0
    previous_time = time.perf_counter()
    last_json_write = 0.0

    try:
        print("System running. Press Q in the display window to stop.")
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Camera frame could not be read.")

            frame_count += 1
            frame_height, frame_width = frame.shape[:2]
            annotated, detections = detector.detect(frame)

            depth_map = (
                depth_estimator.estimate(frame)
                if depth_estimator is not None else None
            )

            for detection in detections:
                detection["depth_estimate_m"] = estimate_object_depth(
                    depth_map, detection["bbox_xyxy"]
                )
                detection.update(risk_assessor.assess(
                    detection=detection,
                    frame_width=frame_width,
                    frame_height=frame_height,
                ))

                priority = detection.get("attention_priority", "UNASSESSED")
                color = {
                    "HIGH": (0, 0, 255),
                    "MEDIUM": (0, 165, 255),
                    "LOW": (0, 200, 0),
                }.get(priority, (180, 180, 180))
                x1, y1, _, _ = map(int, detection["bbox_xyxy"])
                cv2.putText(
                    annotated, f"ATTENTION: {priority}",
                    (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2,
                )

            now = time.perf_counter()
            elapsed = now - previous_time
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps
            previous_time = now

            payload = make_payload(
                frame_count, detections, fps, device,
                depth_estimator is not None,
            )
            # Update API every frame; disk JSON is throttled separately.
            store.update(payload)

            if output_handler is not None and (
                args.json_interval == 0 or now - last_json_write >= args.json_interval
            ):
                output_handler.save_json(payload)
                last_json_write = now

            if not args.no_display:
                cv2.putText(
                    annotated, f"Objects: {len(detections)}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.putText(
                    annotated, f"FPS: {fps:.1f}",
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.putText(
                    annotated, f"Frame: {frame_count}",
                    (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                )
                cv2.imshow("AI Blind Assistant - Computer Vision", annotated)
                if depth_estimator is not None and depth_map is not None:
                    cv2.imshow("Depth Map", depth_estimator.visualize(depth_map))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except Exception as exc:
        store.set_status("error", error=str(exc))
        raise
    finally:
        store.set_status("stopped")
        if api_server is not None:
            api_server.should_exit = True
        camera.release()
        cv2.destroyAllWindows()
        print("=" * 58)
        print("SYSTEM STOPPED")
        print(f"Total frames: {frame_count}")
        print(f"Final FPS: {fps:.2f}")
        if output_handler is not None:
            print(f"JSON: {output_handler.get_output_path()}")
        print("=" * 58)


if __name__ == "__main__":
    main()
