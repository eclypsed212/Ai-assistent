import onnxruntime as ort
import sounddevice as sd 
import numpy as np
import librosa 
import csv
from scipy.io.wavfile import write


device = 1
duration = 3
sample_rate = int(sd.query_devices(device)["default_samplerate"])
target_sample_rate = 16000



#print(sd.query_devices())
#print("Default devices:", sd.default.device)
input("Press Enter to start recording...")
print("Recording...")

audio = sd.rec(
    frames=duration * sample_rate,
    samplerate = sample_rate,
    channels = 1, 
    dtype = "float32",
    device=1
)

sd.wait()
print("Recording finished")

audio = audio.flatten()
write("test_audio.wav", sample_rate, audio)
print("Before resampling:", audio.shape)
audio = librosa.resample(
    audio,
    orig_sr=sample_rate,
    target_sr=target_sample_rate

)
print("After resampling:", audio.shape)
print("Audio peak:", np.max(np.abs(audio)))
print("Audio RMS:", np.sqrt(np.mean(audio ** 2 )))
mel = librosa.feature.melspectrogram(
    y=audio,
    sr=target_sample_rate,
    n_fft=512,
    win_length = 400,
    hop_length = 160,
    n_mels = 64,
    fmin = 125,
    fmax = 7500,
    power = 1.0,
    center = False,
    htk=True,
    norm=None
)

print("Old Mel shape:", mel.shape)
mel = mel[:, :96]
print("New Mel shape:", mel.shape)
mel = mel.T
print("Transposed shape:", mel.shape)
mel = np.log(mel + 0.001)
print("Log Mel shape:", mel.shape)
mel = mel.reshape(1, 1, 96, 64)
print("Final shape:", mel.shape)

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

flat_scores = scores.flatten()
sorted_indices = np.argsort(flat_scores)
top5 = sorted_indices[-5:][::-1]
print("Top 5 indices:", top5)

print("Shape:", scores.shape)
print("Ndim:", scores.ndim)
print("Size:", scores.size)
print("Data Type:", scores.dtype)
print("Max value:", np.max(scores))
print("Min value:", np.min(scores))

class_index = np.argmax(scores)

print("Class index:", class_index)
print("Max score:", np.max(scores))


labels = {}
with open("models/yamnet_class_map.csv", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        labels[int(row["index"])] = row["display_name"]
                  

print("\nTop 5 detected sounds:")

for index in top5:
    print(labels[index], flat_scores[index])


for index, name in labels.items():
    if name == "Clapping":
        print("Clapping index:", index)
        print("Clapping score:", flat_scores[index])