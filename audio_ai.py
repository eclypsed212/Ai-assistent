import onnxruntime as ort
import sounddevice as sd 
import numpy as np
import librosa 
import csv

duration = 1 
sample_rate = 16000

audio = sd.rec(
    frames=duration * sample_rate,
    samplerate = sample_rate,
    channels = 1, 
    dtype = "float32"
)

sd.wait()
audio = audio.flatten()
mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sample_rate,
    n_fft=512,
    win_length = 400,
    hop_length = 160,
    n_mels = 64,
    fmin = 125,
    fmax = 7500,
    power = 1.0,
    center = False
)

print("Old Mel shape:", mel.shape)
mel = mel[:, :96]
mel = mel.T
mel = np.log(mel + 0.001)
mel = mel.reshape(1,1,96,64)

print("Final shape:", mel.shape)

print("Log Mel shape:", mel.shape)
print("Transposed shape:", mel.shape)
print("New Mel shape:", mel.shape)
print("Mel shape:", mel.shape)
print(audio.shape)
print(audio.ndim)
print(audio.dtype)
print(audio)

session = ort.InferenceSession(
   "models/yamnet.onnx",
   providers=["CPUExecutionProvider"]

)
for model_input in session.get_inputs():
    print("Name:", model_input.name)
    print("Shape:", model_input.shape)
    print("Type:", model_input.type)
results = session.run(
    None,
    {"audio": mel}
)
scores = results[0]

print("Shape:", scores.shape)
print("Ndim:", scores.ndim)
print("Size:", scores.size)
print("Data Type:", scores.dtype)
print("Max value:", np.max(scores))
print("Min value:", np.min(scores))

class_index = np.argmax(scores)

print("Class index:", class_index)
print("Max score:", np.max(scores))


with open("models/yamnet_class_map.csv", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if int(row["index"]) == class_index:
            print("Detected sound:", row["display_name"])
            break 
                  

