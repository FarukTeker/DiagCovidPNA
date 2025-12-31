#!/bin/bash
# GPU Setup Script for Mac M1 Pro
# This script downgrades TensorFlow to a Metal-compatible version

echo "=========================================="
echo "Mac M1 Pro GPU Setup"
echo "=========================================="

echo ""
echo "Step 1: Uninstalling current TensorFlow..."
pip3 uninstall -y tensorflow tensorflow-metal tensorflow-macos 2>/dev/null

echo ""
echo "Step 2: Installing TensorFlow 2.15 (Metal compatible)..."
pip3 install tensorflow-macos==2.15.0

echo ""
echo "Step 3: Installing TensorFlow Metal plugin..."
pip3 install tensorflow-metal==1.1.0

echo ""
echo "Step 4: Verifying GPU availability..."
python3 -c "
import tensorflow as tf
print('TensorFlow version:', tf.__version__)
devices = tf.config.list_physical_devices()
print('\\nAvailable devices:')
for d in devices:
    print(f'  {d.device_type}: {d.name}')

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f'\\n✅ SUCCESS: {len(gpus)} GPU(s) detected!')
else:
    print('\\n❌ WARNING: No GPU detected')
"

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
