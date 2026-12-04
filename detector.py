import cv2

from ultralytics import YOLO
from direction import DirectionDetector
from tracker import ObjectTracker


class ObjectDetector:

    def __init__(
        self,
        model_path,
        confidence=0.35,
        image_size=640,
        device=None,
    ):

        print("Loading YOLO model...")

        self.model = YOLO(str(model_path))

        self.confidence = confidence
        self.image_size = image_size
        self.device = device

        self.direction_detector = DirectionDetector()

        self.tracker = ObjectTracker()

        print("YOLO loaded successfully!")
        print("Classes:", len(self.model.names))
        print("YOLO device:", self.device or "Ultralytics auto")

    def detect(self, frame):

        frame_height, frame_width = frame.shape[:2]

        # Run YOLO + ByteTrack on the requested device.
        result = self.tracker.track(
            model=self.model,
            frame=frame,
            confidence=self.confidence,
            image_size=self.image_size,
            device=self.device,
        )

        detections = []

        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:

            coordinates = boxes.xyxy.cpu().tolist()

            class_ids = boxes.cls.int().cpu().tolist()

            confidences = boxes.conf.cpu().tolist()

            # Tracking IDs may not be available immediately
            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
            else:
                track_ids = [None] * len(coordinates)

            for box, class_id, confidence, track_id in zip(
                coordinates,
                class_ids,
                confidences,
                track_ids
            ):

                direction = self.direction_detector.get_direction(
                    box,
                    frame_width
                )

                detection = {
                    "track_id": (
                        int(track_id)
                        if track_id is not None
                        else None
                    ),
                    "class_id": int(class_id),
                    "class_name": self.model.names[class_id],
                    "confidence": round(float(confidence), 4),
                    "bbox_xyxy": [
                        round(float(value), 2)
                        for value in box
                    ],
                    "direction": direction
                }

                detections.append(detection)

        # Draw YOLO annotations
        annotated_frame = result.plot()

        # Draw tracking ID and direction
        for detection in detections:

            x1, y1, x2, y2 = map(
                int,
                detection["bbox_xyxy"]
            )

            track_id = detection["track_id"]

            if track_id is not None:
                label = f"ID: {track_id} | {detection['direction']}"
            else:
                label = f"ID: pending | {detection['direction']}"

            label_y = y2 + 22

            if label_y >= frame_height:
                label_y = max(20, y1 - 10)

            cv2.putText(
                annotated_frame,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        return annotated_frame, detections
