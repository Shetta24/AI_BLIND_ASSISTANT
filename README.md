# AI Blind Assistant — Computer Vision Module

YOLO26n object detection with ByteTrack tracking, LEFT/CENTER/RIGHT image position, Depth Anything V2 depth-map estimates, preliminary attention prioritization, JSON output, and a read-only REST API.

> **Safety notice:** This is a research/prototype module, not a certified mobility aid. A model depth estimate is not automatically a validated physical distance. The output intentionally keeps `distance_m` null until measured against ground truth for the actual camera and environment. Do not rely on this software alone for safe navigation.

## Target laptop

- Windows 10/11 or Linux.
- Python 3.10–3.12 recommended for predictable ML-package compatibility. Verify Python 3.13 support against the selected PyTorch/Transformers releases before deployment.
- NVIDIA GPU optional. CUDA is used only when a CUDA-enabled PyTorch build is installed and available; otherwise choose CPU.
- Built-in webcam or USB camera supported by OpenCV.

## Setup

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch separately using the official selector at https://pytorch.org/get-started/locally/. For an NVIDIA laptop, select the CUDA build appropriate to the installed driver and platform. For CPU-only systems, select CPU. A driver by itself does not make a CPU-only PyTorch build use the GPU.

Then:

```bash
pip install -r requirements.txt
```

## Model files

Place `yolo26n.pt` in `models/yolo26n.pt` (recommended) or the project root. Alternatively pass `--model PATH`. Depth Anything V2 weights are fetched/cached from Hugging Face on first use, so the first run needs internet access.

## Run

```bash
python main.py
```

Options:

```bash
python main.py --camera 1
python main.py --device cpu
python main.py --no-depth
python main.py --no-display
python main.py --no-json
python main.py --no-api
python main.py --api-host 0.0.0.0 --api-port 8000
python main.py --model models/yolo26n.pt --confidence 0.4
```

Press Q in the OpenCV window to stop. JSON is written to `output/latest_detection.json`. API docs are at `http://127.0.0.1:8000/docs`.

For another device on the same trusted private LAN, use `--api-host 0.0.0.0`, allow TCP port 8000 only on the private network, and call the laptop's LAN IP. The API has no authentication or TLS; never expose it to the public internet. Add authentication, TLS and restricted CORS before production.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health and runtime device status |
| GET | `/status` | Runtime state |
| GET | `/latest` | Latest complete frame result |
| GET | `/objects` | Latest object list |
| GET | `/docs` | Swagger/OpenAPI docs |

Example: `curl http://127.0.0.1:8000/latest`

This is a read-only latest-result API, not a video stream or hardware-control API. Client software should handle HTTP 503 before the first frame is processed.

## Output interpretation

- `direction` is relative to the camera image, not world coordinates.
- `attention_priority` is a preliminary heuristic based on detection confidence, class, image position and bounding-box area.
- `risk_level` remains UNKNOWN; the heuristic is not a validated collision predictor.
- `depth_estimate_m` is a model estimate and must be checked against measured distances on the target camera.
- `distance_m` intentionally remains null until a documented calibration/validation procedure justifies publishing physical distance.

## Tests and benchmark

```bash
python -m pytest -q tests/
python benchmark.py
python calibrate_depth.py
```

Benchmark requires the camera, YOLO weights and Depth Anything weights. Preserve actual reports as evidence; do not claim FPS or distance accuracy unless measured on the target hardware.

See [HARDWARE_INTEGRATION.md](HARDWARE_INTEGRATION.md) for the integration contract. The mobile-app team owns polling, audio guidance and app behavior. The hardware team owns firmware, sensor fusion and low-level device communication.
