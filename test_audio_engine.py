import queue
import numpy as np
import sounddevice as sd

SR = 44100
AUDIO_BUF = 128
MAX_VOICES = 24

def _synth_kick(sr: int = SR, dur: float = 0.75) -> np.ndarray:
    n = int(sr * dur)
    t = np.linspace(0, dur, n, False)
    pitch = 38 + 147 * np.exp(-t * 42)
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    body  = np.sin(phase) * np.exp(-t * 5.0) * 0.90
    click = np.random.default_rng(0).standard_normal(n) * np.exp(-t * 220) * 0.40
    return np.clip(body + click, -1, 1).astype(np.float32)

class _Voice:
    __slots__ = ('sample', 'pos', 'gain', 'active')
    def __init__(self):
        self.sample: np.ndarray = None
        self.pos: int = 0
        self.gain: float = 1.0
        self.active: bool = False

class AudioEngine:
    def __init__(self, samples):
        self.samples = samples
        self.hit_queue = queue.SimpleQueue()
        self._voices = [_Voice() for _ in range(MAX_VOICES)]
        self._mix_buf = np.zeros(AUDIO_BUF, dtype=np.float32)
        self._enabled = True

    def start(self):
        print("Starting audio stream...")
        self._stream = sd.OutputStream(
            samplerate=SR,
            blocksize=AUDIO_BUF,
            dtype='float32',
            channels=2,
            callback=self._callback,
            latency='low',
        )
        self._stream.start()
        print("Stream started!")

    def _callback(self, outdata, frames, time_info, status):
        buf = self._mix_buf
        buf[:] = 0.0
        while True:
            try:
                sid, vel = self.hit_queue.get_nowait()
                print(f"[callback] Playing: {sid}, vel={vel}")
                sample = self.samples.get(sid)
                if sample is not None:
                    for v in self._voices:
                        if not v.active:
                            v.sample = sample
                            v.pos = 0
                            v.gain = 0.2 + vel * 0.8
                            v.active = True
                            break
            except queue.Empty:
                break
        for v in self._voices:
            if not v.active:
                continue
            remaining = len(v.sample) - v.pos
            n = min(frames, remaining)
            buf[:n] += v.sample[v.pos:v.pos + n] * v.gain
            v.pos += n
            if v.pos >= len(v.sample):
                v.active = False
        np.clip(buf, -1.0, 1.0, out=buf)
        outdata[:, 0] = buf
        if outdata.shape[1] > 1:
            outdata[:, 1] = buf

    def play(self, sample_id, velocity=0.8):
        print(f"[play] Queueing: {sample_id}")
        self.hit_queue.put_nowait((sample_id, velocity))

print("Creating samples...")
samples = {'kick': _synth_kick()}
print(f"Sample shape: {samples['kick'].shape}")

print("\nCreating engine...")
engine = AudioEngine(samples)

print("\nStarting...")
engine.start()

print("\nPlaying kick...")
engine.play('kick', 0.8)

import time
time.sleep(3)

print("\nDone.")