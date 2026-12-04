
import os
from ultralytics import YOLO

# Create models directory
os.makedirs("models", exist_ok=True)

print("=" * 40)
print("DOWNLOADING YOLO26n MODEL")
print("=" * 40)

# Load pretrained model
# Ultralytics downloads the weights automatically
model = YOLO("models/yolo26n.pt")

print("\nModel downloaded and loaded successfully!")

# Display model information
model.info()

print("\nAVAILABLE OBJECT CLASSES:")
print("-" * 40)

for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")

print("\nTotal classes:", len(model.names))

print("\nMODEL READY!")
