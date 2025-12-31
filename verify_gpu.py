import tensorflow as tf
import sys

print(f"Python Version: {sys.version}")
print(f"TensorFlow Version: {tf.__version__}")

gpus = tf.config.list_physical_devices('GPU')
print(f"\nNum GPUs Available: {len(gpus)}")

if len(gpus) > 0:
    for gpu in gpus:
        print(f"  Name: {gpu.name}")
        print(f"  Type: {gpu.device_type}")
    print("\nSUCCESS: Metal GPU acceleration is ENABLED!")
else:
    print("\nWARNING: No GPU detected. Running on CPU.")
