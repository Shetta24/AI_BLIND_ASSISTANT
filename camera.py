
import cv2


class Camera:

    def __init__(self, source=0, width=640, height=480):

        # Open webcam
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise RuntimeError("ERROR: Cannot open webcam!")

        # Set camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        print("Camera initialized successfully!")

    def read(self):

        # Capture frame
        success, frame = self.cap.read()

        return success, frame

    def release(self):

        # Release webcam
        if self.cap is not None:
            self.cap.release()

        print("Camera released successfully!")
