
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import colors


class YOLOSpotlight:

    def __init__(
        self,
        model="yolo26n.pt",
        source=0,
        crop_size=(400, 400),
        confidence=0.35,
        save_path="YOLO-spotlight.avi"
    ):

        # 1. Load YOLO model
        print("Loading YOLO model...")
        self.model = YOLO(model)
        self.names = self.model.names

        # 2. Open camera or video
        print("Opening video source...")
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera/video source: {source}"
            )

        # 3. Get video properties
        self.width = int(
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.height = int(
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        fps = self.cap.get(cv2.CAP_PROP_FPS)

        # Handle invalid FPS
        if not np.isfinite(fps) or fps <= 0 or fps > 120:
            fps = 30.0

        # 4. Initialize video writer
        self.writer = None

        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")

            self.writer = cv2.VideoWriter(
                save_path,
                fourcc,
                fps,
                (self.width, self.height)
            )

            if not self.writer.isOpened():
                print("Warning: Could not create output video.")
                self.writer.release()
                self.writer = None

        # 5. Detection settings
        self.crop_size = crop_size
        self.crop_pad = 10
        self.crop_margin = 10
        self.confidence = confidence

        # 6. Tracking settings
        self.tracker_config = "bytetrack.yaml"

        self.selected_id = None
        self.current_data = None

        # 7. Window setup
        self.window_name = "YOLO Interactive Spotlight"

        cv2.namedWindow(
            self.window_name,
            cv2.WINDOW_AUTOSIZE
        )

        cv2.setMouseCallback(
            self.window_name,
            self.mouse_callback
        )

        print("YOLO Spotlight initialized successfully!")

    # ==========================================
    # MOUSE CALLBACK
    # ==========================================

    def mouse_callback(self, event, x, y, flags, param):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.current_data is None:
            return

        boxes, ids = self.current_data

        if ids is None:
            return

        clicked_id = None

        for box, track_id in zip(boxes, ids):

            x1, y1, x2, y2 = box

            if x1 <= x <= x2 and y1 <= y <= y2:
                clicked_id = int(track_id)
                break

        self.selected_id = clicked_id

        if clicked_id is not None:
            print(f"Selected Object ID: {clicked_id}")
        else:
            print("No object selected.")

    # ==========================================
    # OBJECT CROPPING
    # ==========================================

    def crop_object(self, frame, box):

        h, w = frame.shape[:2]

        x1, y1, x2, y2 = np.asarray(box).astype(int)

        # Add padding and check boundaries
        x1 = max(0, x1 - self.crop_pad)
        y1 = max(0, y1 - self.crop_pad)

        x2 = min(w, x2 + self.crop_pad)
        y2 = min(h, y2 + self.crop_pad)

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        ch, cw = crop.shape[:2]

        # Resize while maintaining aspect ratio
        max_w = min(self.crop_size[0], w - 2 * self.crop_margin)
        max_h = min(self.crop_size[1], h - 2 * self.crop_margin)

        if max_w <= 0 or max_h <= 0:
            return None

        scale = min(max_w / cw, max_h / ch)

        new_w = max(1, int(cw * scale))
        new_h = max(1, int(ch * scale))

        resized = cv2.resize(
            crop,
            (new_w, new_h)
        )

        return resized

    # ==========================================
    # DISPLAY CROP OVERLAY
    # ==========================================

    def add_crop_overlay(self, frame, crop):

        if crop is None:
            return frame

        h, w = frame.shape[:2]

        ch, cw = crop.shape[:2]

        # Top-right corner
        x1 = w - cw - self.crop_margin
        y1 = self.crop_margin

        x2 = x1 + cw
        y2 = y1 + ch

        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            return frame

        # Green border
        cv2.rectangle(
            frame,
            (x1 - 2, y1 - 2),
            (x2 + 2, y2 + 2),
            (0, 255, 0),
            3
        )

        # Display selected object
        frame[y1:y2, x1:x2] = crop

        cv2.putText(
            frame,
            "Selected Object",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        return frame

    # ==========================================
    # PROCESS SELECTED OBJECT
    # ==========================================

    def process_selected_object(self, frame, boxes, ids):

        if self.selected_id is None or ids is None:
            return frame

        for box, track_id in zip(boxes, ids):

            if int(track_id) == self.selected_id:

                crop = self.crop_object(
                    frame.copy(),
                    box
                )

                return self.add_crop_overlay(frame, crop)

        # Selected object is no longer tracked
        print(f"Object ID {self.selected_id} lost.")

        self.selected_id = None

        return frame

    # ==========================================
    # MAIN DETECTION LOOP
    # ==========================================

    def run(self):

        print("\n" + "=" * 45)
        print("YOLO INTERACTIVE OBJECT TRACKING")
        print("=" * 45)

        print("Click an object to select it.")
        print("Press Q to quit.")
        print("Press C to clear selection.")

        frame_id = 0

        try:

            while self.cap.isOpened():

                # Read frame
                success, frame = self.cap.read()

                if not success:
                    print("End of video or camera error.")
                    break

                frame_id += 1

                # Keep original frame for cropping
                original_frame = frame.copy()

                # Run YOLO tracking
                results = self.model.track(
                    source=frame,
                    persist=True,
                    tracker=self.tracker_config,
                    conf=self.confidence,
                    verbose=False
                )

                result = results[0]

                boxes = result.boxes

                box_coordinates = np.empty((0, 4))
                track_ids = None

                if boxes is not None and len(boxes) > 0:

                    box_coordinates = (
                        boxes.xyxy.cpu().numpy()
                    )

                    class_ids = (
                        boxes.cls.int().cpu().tolist()
                    )

                    confidences = (
                        boxes.conf.cpu().tolist()
                    )

                    if boxes.id is not None:

                        track_ids = (
                            boxes.id.int().cpu().tolist()
                        )

                    self.current_data = (
                        box_coordinates,
                        track_ids
                    )

                    # Draw detections
                    for i, box in enumerate(box_coordinates):

                        x1, y1, x2, y2 = box.astype(int)

                        cls_id = class_ids[i]

                        confidence = confidences[i]

                        class_name = self.names[cls_id]

                        label = (
                            f"{class_name} "
                            f"{confidence:.2f}"
                        )

                        # Add tracking ID
                        if track_ids is not None:

                            label += f" ID:{track_ids[i]}"

                        color = colors(cls_id, True)

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            color,
                            2
                        )

                        cv2.putText(
                            frame,
                            label,
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2
                        )

                else:

                    self.current_data = None

                # Process selected object
                if track_ids is not None:

                    frame = self.process_selected_object(
                        frame,
                        box_coordinates,
                        track_ids
                    )

                elif self.selected_id is not None:

                    print("Tracking ID unavailable.")
                    self.selected_id = None

                # Display frame counter
                cv2.putText(
                    frame,
                    f"Frame: {frame_id}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Save output
                if self.writer is not None:
                    self.writer.write(frame)

                # Show video
                cv2.imshow(
                    self.window_name,
                    frame
                )

                # Keyboard controls
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("c"):

                    self.selected_id = None

                    print("Selection cleared.")

        finally:

            # Release resources
            self.cap.release()

            if self.writer is not None:
                self.writer.release()

            cv2.destroyAllWindows()

            print("\nYOLO Spotlight stopped.")
            print("Resources released.")


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    tracker = YOLOSpotlight(
        model="yolo26n.pt",
        source=0,
        crop_size=(400, 400),
        confidence=0.35,
        save_path="YOLO-spotlight.avi"
    )

    tracker.run()
