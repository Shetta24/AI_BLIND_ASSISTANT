# Hardware Integration Contract

## Scope

This document defines the Computer Vision module's outputs for the mobile-app and hardware teams. It does not implement the mobile app, shoe firmware, Bluetooth/serial protocol, audio guidance or actuator control.

## Laptop deployment

1. Install Python, the appropriate PyTorch CPU/CUDA build and the packages in requirements.txt.
2. Put YOLO weights at models/yolo26n.pt.
3. Start locally with `python main.py` (API binds to 127.0.0.1).
4. For another device on the same trusted private LAN, start with `python main.py --api-host 0.0.0.0 --api-port 8000`.
5. Find the laptop's LAN IP and allow TCP 8000 only on the private network.
6. Test `http://<LAPTOP_LAN_IP>:8000/health`, then request `/latest`.

## REST endpoints

- GET /health — health, state and runtime device details.
- GET /status — runtime status.
- GET /latest — latest processed frame result.
- GET /objects — latest frame metadata and objects.
- GET /docs — interactive API documentation.

The API returns the newest processed frame; it is not a continuous video stream. Poll at a controlled rate (for example, 2–5 requests per second) and handle HTTP 503 until the first result is available.

## JSON file

The module writes `output/latest_detection.json` by default using an atomic file replacement. A local process can read it. Do not run multiple writers against this same path.

## Object fields

| Field | Meaning |
|---|---|
| track_id | ByteTrack ID when available |
| class_name / class_id | YOLO class label and numeric ID |
| confidence | YOLO confidence score |
| bbox_xyxy | Pixel coordinates [x1,y1,x2,y2] |
| direction | LEFT/CENTER/RIGHT relative to the image |
| depth_estimate_m | Model estimate; validate before safety use |
| distance_m | null until physical distance is calibrated and validated |
| distance_status | Explicit estimate-validation status |
| attention_priority | Preliminary LOW/MEDIUM/HIGH/UNASSESSED heuristic |
| risk_level | UNKNOWN until a validated risk method exists |
| warning_message | Preliminary human-readable message |

## Safety and security constraints

- LEFT/CENTER/RIGHT are image-relative. Document camera mounting orientation and test it.
- A monocular depth model's metric-looking output must not be assumed accurate for this camera. Validate against measured ground truth across relevant distances, objects, lighting and angles.
- The risk assessment is a heuristic, not a certified collision predictor.
- Do not directly actuate vibration motors or issue safety-critical navigation commands from these prototype fields without independent validation, fail-safe design and system-level testing.
- The development REST API has no authentication or TLS and currently permits broad CORS. Keep it local or on a trusted private LAN; add authentication, TLS and restricted CORS before production.
- The mobile team owns HTTP polling, audio output, reconnect behavior and app permissions. The hardware team owns shoe/headband firmware and low-level sensor/actuator communication.
