import librosa
import numpy as np
import onnxruntime as ort
import csv

audio, sample_rate = librosa.load(
    "clapping.wav",
    sr=16000
)


print("Audio shape:", audio.shape)
print("Sample rate:", sample_rate)
print("Data type:", audio.dtype)
print("Duration:", len(audio) / sample_rate)
print("Audio peak:", np.max(np.abs(audio)))


mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sample_rate,
    n_fft=512,
    win_length=400,
    hop_length=160,
    n_mels=64,
    fmin=125,
    fmax=7500,
    power=1.0,
    center=False,
    htk=True,
    norm=None
)

print("Mel shape:", mel.shape)
print("Mel min:", np.min(mel))
print("Mel max:", np.max(mel))


log_mel = np.log(mel + 0.001)

print("Log Mel shape:", log_mel.shape)
print("Log Mel min:", np.min(log_mel))
print("Log Mel max:", np.max(log_mel))

part = log_mel[:, :96]
print("Sliced shape:", part.shape)
part = part.T
print("Transposed shape:", part.shape)
part = part.reshape(1, 1, 96, 64)
print("Final shape:", part.shape)


session = ort.InferenceSession(
    "models/yamnet.onnx",
    providers=["CPUExecutionProvider"]
)

results = session.run(None, {"audio": part})

scores = results[0]
flat_scores = scores.flatten()

print("Scores shape:", scores.shape)
print("Clapping score:", flat_scores[58])

labels = {}

with open("models/yamnet_class_map.csv", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        labels[int(row["index"])] = row["display_name"]

sorted_indices = np.argsort(flat_scores)
top5 = sorted_indices[-5:][::-1]

print("Top 5 detected sounds:")

for index in top5:
    print(labels[index], flat_scores[index])


metadata = session.get_modelmeta()

print("Producer:", metadata.producer_name)
print("Description:", metadata.description)
print("Graph name:", metadata.graph_name)
print("Version:", metadata.version)
print("Custom metadata:", metadata.custom_metadata_map)

print("\nModel outputs:")

for output in session.get_outputs():
    print("Name:", output.name)
    print("Shape:", output.shape)
    print("Type:", output.type)