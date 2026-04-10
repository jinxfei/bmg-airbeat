#!/usr/bin/env python3
# 简单的启动测试脚本

print("Testing AIRBEAT Spike startup...")

# 尝试导入所有必要的库
try:
    import cv2
    print("✓ OpenCV imported successfully")
except Exception as e:
    print(f"✗ OpenCV import failed: {e}")

try:
    import mediapipe as mp
    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision
    print("✓ MediaPipe imported successfully")
except Exception as e:
    print(f"✗ MediaPipe import failed: {e}")

try:
    import numpy as np
    print("✓ NumPy imported successfully")
except Exception as e:
    print(f"✗ NumPy import failed: {e}")

try:
    import sounddevice as sd
    print("✓ SoundDevice imported successfully")
except Exception as e:
    print(f"✗ SoundDevice import failed: {e}")

try:
    from PIL import Image, ImageDraw, ImageFont
    print("✓ PIL imported successfully")
except Exception as e:
    print(f"✗ PIL import failed: {e}")

print("\nStartup test completed.")
