from __future__ import annotations

import threading
import time
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


class LatestResultStore:
    """Thread-safe in-memory store shared by the vision loop and REST API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._status: dict[str, Any] = {
            "state": "starting",
            "started_at": None,
            "device": None,
            "cuda_available": None,
            "error": None,
        }

    def update(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._latest = payload

    def get_latest(self) -> dict[str, Any] | None:
        with self._lock:
            return self._latest

    def set_status(self, state: str, **details: Any) -> None:
        with self._lock:
            self._status.update(details)
            self._status["state"] = state
            if state == "running" and self._status["started_at"] is None:
                self._status["started_at"] = time.time()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)


def create_app(store: LatestResultStore) -> FastAPI:
    app = FastAPI(
        title="AI Blind Assistant - Computer Vision API",
        description=(
            "Read-only API exposing the latest object detections, "
            "directions, depth estimates, and attention assessments."
        ),
        version="1.0.0",
    )

    # CORS is open for local integration convenience. Keep this API on a
    # trusted network; it does not implement authentication.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @app.get("/", tags=["system"])
    def root() -> dict[str, str]:
        return {
            "name": "AI Blind Assistant Computer Vision API",
            "docs": "/docs",
            "health": "/health",
            "latest_result": "/latest",
        }

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        status = store.get_status()
        return {
            "ok": status["state"] == "running",
            **status,
        }

    @app.get("/status", tags=["system"])
    def status() -> dict[str, Any]:
        return store.get_status()

    @app.get("/latest", tags=["detections"])
    def latest() -> dict[str, Any]:
        payload = store.get_latest()
        if payload is None:
            raise HTTPException(
                status_code=503,
                detail="No frame has been processed yet.",
            )
        return payload

    @app.get("/objects", tags=["detections"])
    def objects() -> dict[str, Any]:
        payload = store.get_latest()
        if payload is None:
            raise HTTPException(
                status_code=503,
                detail="No frame has been processed yet.",
            )
        return {
            "frame_id": payload.get("frame_id"),
            "timestamp_utc": payload.get("timestamp_utc"),
            "objects": payload.get("objects", []),
        }

    return app


def start_api_server(
    store: LatestResultStore,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> tuple[uvicorn.Server, threading.Thread]:
    """Start Uvicorn in a background thread and wait briefly for startup."""

    config = uvicorn.Config(
        app=create_app(store),
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run,
        name="computer-vision-api",
        daemon=True,
    )
    thread.start()

    for _ in range(50):
        if server.started:
            return server, thread
        if not thread.is_alive():
            raise RuntimeError(
                f"REST API failed to start on {host}:{port}. "
                "Check whether the port is already in use."
            )
        time.sleep(0.1)

    server.should_exit = True
    raise RuntimeError(
        f"REST API startup timed out on {host}:{port}."
    )
