
import cv2
from matplotlib import pyplot as plt

# Open the camera
cap = cv2.VideoCapture(0)

# Capture one frame
ret, frame = cap.read()

print(ret)

if ret:
    print(frame.shape)

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Display the image
    plt.imshow(frame)
    plt.axis("off")
    plt.show()

else:
    print("Failed to capture image")

# Release camera
cap.release()
