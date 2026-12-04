
import json

from pathlib import Path

from datetime import datetime, timezone


class OutputHandler:

    def __init__(self, output_dir):

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.output_file = (
            self.output_dir / "latest_detection.json"
        )

        print("JSON Output Handler initialized!")

    def build_payload(
        self,
        frame_id,
        detections,
        fps=None
    ):

        objects = []

        for detection in detections:

            depth = detection.get(
                "depth_estimate_m"
            )

            distance_status = detection.get(
                "distance_status",
                "UNAVAILABLE"
            )

            obj = {

                "track_id": detection.get("track_id"),

                "class_id": int(
                    detection["class_id"]
                ),

                "class_name": detection["class_name"],

                "confidence": float(
                    detection["confidence"]
                ),

                "bbox_xyxy": [
                    float(value)
                    for value in detection["bbox_xyxy"]
                ],

                "direction": detection["direction"],

                "depth_estimate_m": (
                    float(depth)
                    if depth is not None
                    else None
                ),

                "distance_m": None,

                "distance_status": distance_status,

                "is_obstacle_candidate": detection.get(
                    "is_obstacle_candidate",
                    False
                ),

                "attention_priority": detection.get(
                    "attention_priority",
                    "UNASSESSED"
                ),

                "risk_level": detection.get(
                    "risk_level",
                    "UNKNOWN"
                ),

                "risk_status": detection.get(
                    "risk_status",
                    "NOT_VALIDATED"
                ),

                "assessment_reason": detection.get(
                    "assessment_reason",
                    "NOT_ASSESSED"
                ),

                "warning_message": detection.get(
                    "warning_message",
                    "No assessment available."
                ),

                "bbox_area_ratio": detection.get(
                    "bbox_area_ratio",
                    0.0
                )

            }

            objects.append(obj)

        payload = {

            "schema_version": "1.1",

            "frame_id": int(frame_id),

            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),

            "source": "webcam",

            "fps": (
                round(float(fps), 2)
                if fps is not None
                else None
            ),

            "objects": objects

        }

        return payload

    def save_json(self, payload):

        temp_file = self.output_file.with_suffix(
            ".tmp"
        )

        with open(
            temp_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                payload,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        temp_file.replace(
            self.output_file
        )

    def get_output_path(self):

        return self.output_file
