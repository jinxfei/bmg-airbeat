import sounddevice as sd
import numpy as np

print("Testing audio...")
try:
    # 生成1秒的测试音
    data = np.sin(440 * 2 * np.pi * np.linspace(0, 1, 44100)).astype(np.float32)
    sd.play(data, 44100, device=3)
    sd.wait()
    print("Audio test completed!")
except Exception as e:
    print(f"Error: {e}")