import librosa
import numpy as np

import onnxruntime as ort
import csv

from scipy.signal.windows import hann

audio, sample_rate = librosa.load(
    "clapping.wav",
    sr=16000
)

frames = librosa.util.frame(
    audio,
    frame_length=400,
    hop_length=160
)

print("Audio shape:", audio.shape)
print("Frames shape:", frames.shape)

window = hann(400, sym=False)

print("Window shape:", window.shape)
print("Window min:", np.min(window))
print("Window max:", np.max(window))

windowed_frames = frames * window[:, np.newaxis]

print("Windowed frames shape:", windowed_frames.shape)

fft = np.fft.rfft(
    windowed_frames,
    n=512,
    axis=0
)

print("FFT shape:", fft.shape)
print("FFT dtype:", fft.dtype)


magnitude = np.abs(fft)

print("Magnitude shape:", magnitude.shape)
print("Magnitude dtype:", magnitude.dtype)
print("Magnitude min:", np.min(magnitude))
print("Magnitude max:", np.max(magnitude))


mel_filters = librosa.filters.mel(
    sr=sample_rate,
    n_fft=512,
    n_mels=64,
    fmin=125,
    fmax=7500,
    htk=True,
    norm=None
)

print("Mel filters shape:", mel_filters.shape)

mel = mel_filters @ magnitude

print("Mel shape:", mel.shape)
print("Mel min:", np.min(mel))
print("Mel max:", np.max(mel))


log_mel = np.log(mel + 0.001)

print("Log mel shape:", log_mel.shape)
print("Log mel min:", np.min(log_mel))
print("Log mel max:", np.max(log_mel))
print("Log mel dtype:", log_mel.dtype)


session = ort.InferenceSession("models/yamnet.onnx", 
                               providers=["CPUExecutionProvider"])


labels = {}

with open("models/yamnet_class_map.csv", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        labels[int(row["index"])] = row["display_name"]



for start in range(0,288,96):
    end = start + 96

    part = log_mel[:, start:end]
    part = part.T
    part = part.reshape(1, 1, 96, 64)
    part = part.astype(np.float32)


    results = session.run(None, {"audio": part})

    flat_scores = results[0].flatten()

    sorted_indices = np.argsort(flat_scores)
    top5 = sorted_indices[-5:][::-1]

    print("\nAudio segment:", start, "-", end)
    print("Top 5 detected sounds:")

    for index in top5:
        print(labels[index], flat_scores[index])

    print("Clapping score:", flat_scores[58])
