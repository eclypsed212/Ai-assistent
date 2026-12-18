import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

device = 1
duration = 5

info = sd.query_devices(device)
sample_rate = int(info["default_samplerate"])

print("Microphone:", info["name"])
print("Sample rate:", sample_rate)

input("Press Enter to start recording...")

print("Recording...")

audio = sd.rec(
    frames=duration * sample_rate,
    samplerate=sample_rate,
    channels=1,
    dtype="float32",
    device=device
)

sd.wait()

print("Recording finished")
print("Audio peak:", np.max(np.abs(audio)))
print("Audio RMS:", np.sqrt(np.mean(audio ** 2)))

write("test_audio.wav", sample_rate, audio)