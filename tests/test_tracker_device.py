from tracker import ObjectTracker


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def track(self, **kwargs):
        self.kwargs = kwargs
        return ["fake-result"]


def test_explicit_device_is_forwarded_to_yolo():
    model = FakeModel()
    tracker = ObjectTracker()

    result = tracker.track(
        model=model,
        frame="fake-frame",
        device="cpu",
    )

    assert result == "fake-result"
    assert model.kwargs["device"] == "cpu"


def test_auto_device_leaves_ultralytics_default_unchanged():
    model = FakeModel()
    tracker = ObjectTracker()

    tracker.track(
        model=model,
        frame="fake-frame",
        device=None,
    )

    assert "device" not in model.kwargs
