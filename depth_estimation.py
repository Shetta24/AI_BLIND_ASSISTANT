import cv2
import torch
import numpy as np

from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthEstimator:
    MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    def __init__(self, device=None):
        if device is None or str(device).lower() == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            normalized = str(device)
            if normalized == "0":
                normalized = "cuda:0"
            self.device = torch.device(normalized)
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA depth device requested but CUDA is unavailable.")

        print("Loading Depth Anything V2...")
        print("Device:", self.device)
        self.processor = AutoImageProcessor.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()
        print("Depth model loaded successfully!")

    def estimate(self, frame):
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            prediction = torch.nn.functional.interpolate(
                outputs.predicted_depth.unsqueeze(1),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            )
        return prediction.squeeze().cpu().numpy()

    def visualize(self, depth_map):
        valid = np.isfinite(depth_map)
        if not valid.any():
            return np.zeros((*depth_map.shape, 3), dtype=np.uint8)
        low = np.percentile(depth_map[valid], 2)
        high = np.percentile(depth_map[valid], 98)
        if high <= low:
            normalized = np.zeros(depth_map.shape, dtype=np.uint8)
        else:
            normalized = np.clip((depth_map - low) / (high - low), 0, 1)
            normalized = (normalized * 255).astype(np.uint8)
        return cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
