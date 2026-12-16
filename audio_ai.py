import onnxruntime as ort
import sounddevice as sd 
import numpy as np
import librosa 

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

print("Output shape:", scores.shape)
print("Output type:", scores.dtype)
print("Maximum score:", np.max(scores))

