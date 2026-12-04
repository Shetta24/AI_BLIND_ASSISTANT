
import cv2
import torch
import numpy as np

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation
)


class DepthEstimator:

    MODEL_NAME = (
        "depth-anything/"
        "Depth-Anything-V2-Metric-Indoor-Small-hf"
    )

    def __init__(self):

        # Select available device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Loading Depth Anything V2...")
        print("Device:", self.device)

        # Load image processor
        self.processor = AutoImageProcessor.from_pretrained(
            self.MODEL_NAME
        )

        # Load pretrained model
        self.model = AutoModelForDepthEstimation.from_pretrained(
            self.MODEL_NAME
        )

        self.model.to(self.device)
        self.model.eval()

        print("Depth model loaded successfully!")

    def estimate(self, frame):

        # Original frame dimensions
        height, width = frame.shape[:2]

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb_frame)

        # Prepare model input
        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # Run depth estimation
        with torch.inference_mode():

            outputs = self.model(**inputs)

            predicted_depth = outputs.predicted_depth

            # Resize depth map to original frame dimensions
            prediction = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=(height, width),
                mode="bicubic",
                align_corners=False
            )

        # Convert to NumPy
        depth_map = (
            prediction.squeeze().cpu().numpy()
        )

        return depth_map

    def visualize(self, depth_map):

        # Visualization only, not metric calibration
        valid = np.isfinite(depth_map)

        if not valid.any():
            return np.zeros(
                (*depth_map.shape, 3),
                dtype=np.uint8
            )

        low = np.percentile(depth_map[valid], 2)
        high = np.percentile(depth_map[valid], 98)

        if high <= low:
            normalized = np.zeros(
                depth_map.shape,
                dtype=np.uint8
            )
        else:
            normalized = np.clip(
                (depth_map - low) / (high - low),
                0,
                1
            )

            normalized = (
                normalized * 255
            ).astype(np.uint8)

        # Apply color map
        colored_depth = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_TURBO
        )

        return colored_depth
