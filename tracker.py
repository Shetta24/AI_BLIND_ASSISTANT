class ObjectTracker:

    def __init__(self, tracker_config="bytetrack.yaml"):

        self.tracker_config = tracker_config

        print("ByteTrack initialized!")

    def track(
        self,
        model,
        frame,
        confidence=0.35,
        image_size=640,
        device=None,
    ):
        # Keep Ultralytics' automatic device selection unless the caller
        # explicitly requests CPU or a CUDA device.
        track_args = {
            "source": frame,
            "persist": True,
            "tracker": self.tracker_config,
            "conf": confidence,
            "imgsz": image_size,
            "verbose": False,
        }
        if device is not None:
            track_args["device"] = device

        results = model.track(**track_args)

        return results[0]
