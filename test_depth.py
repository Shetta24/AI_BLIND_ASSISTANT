
import cv2
import numpy as np

from depth_estimation import DepthEstimator


def main():

    print("Starting Depth Estimation Test...")

    # Load depth model
    depth_model = DepthEstimator()

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    print("Camera connected!")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                print("Failed to read frame")
                break

            # Estimate depth
            depth_map = depth_model.estimate(frame)

            # Visualize depth
            depth_visual = depth_model.visualize(
                depth_map
            )

            # Add labels
            cv2.putText(
                frame,
                "Original Camera",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                depth_visual,
                "Depth Visualization",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Display both images
            combined = np.hstack([
                frame,
                depth_visual
            ])

            cv2.imshow(
                "Depth Anything V2 Test",
                combined
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("Depth test finished.")


if __name__ == "__main__":
    main()
