
import sys
import platform
import subprocess
import torch

print("=" * 50)
print("NVIDIA GPU DIAGNOSTIC")
print("=" * 50)

print("\n1. Python Information")

print("Python version:", sys.version)
print("Platform:", platform.platform())

print("\n2. PyTorch Information")

print("PyTorch version:", torch.__version__)

print("CUDA build version:", torch.version.cuda)

print(
    "CUDA available:",
    torch.cuda.is_available()
)

print("\n3. GPU Information")

if torch.cuda.is_available():

    print("GPU detected!")

    print(
        "GPU name:",
        torch.cuda.get_device_name(0)
    )

    print(
        "GPU count:",
        torch.cuda.device_count()
    )

    print(
        "CUDA device:",
        torch.cuda.current_device()
    )

else:

    print("NVIDIA GPU is NOT available to PyTorch.")

print("\n4. NVIDIA Driver Information")

try:

    result = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True,
        timeout=15
    )

    if result.returncode == 0:

        print(result.stdout)

    else:

        print("nvidia-smi returned an error:")
        print(result.stderr)

except FileNotFoundError:

    print("nvidia-smi was not found.")

except Exception as error:

    print("Diagnostic error:", error)

print("\n" + "=" * 50)
print("DIAGNOSTIC FINISHED")
print("=" * 50)
