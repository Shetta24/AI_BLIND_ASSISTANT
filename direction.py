
class DirectionDetector:

    def __init__(self, left_threshold=1/3, right_threshold=2/3):

        self.left_threshold = left_threshold
        self.right_threshold = right_threshold

    def get_direction(self, bbox, frame_width):

        # Extract bounding box coordinates
        x1, y1, x2, y2 = bbox

        # Calculate object center
        center_x = (x1 + x2) / 2

        # Normalize horizontal position
        relative_x = center_x / frame_width

        # Determine direction
        if relative_x < self.left_threshold:

            return "LEFT"

        elif relative_x > self.right_threshold:

            return "RIGHT"

        else:

            return "CENTER"
