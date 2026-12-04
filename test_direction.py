
from direction import DirectionDetector

detector = DirectionDetector()

frame_width = 640

test_boxes = [
    [20, 100, 150, 300],
    [250, 100, 390, 300],
    [480, 100, 620, 300]
]

for box in test_boxes:

    direction = detector.get_direction(
        box,
        frame_width
    )

    print(
        f"Bounding Box: {box} --> {direction}"
    )
