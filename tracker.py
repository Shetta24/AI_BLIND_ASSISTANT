
class ObjectTracker:

    def __init__(self, tracker_config="bytetrack.yaml"):

        self.tracker_config = tracker_config

        print("ByteTrack initialized!")

    def track(self, model, frame, confidence=0.35, image_size=640):

        results = model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            conf=confidence,
            imgsz=image_size,
            verbose=False
        )

        return results[0]
