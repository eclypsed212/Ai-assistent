import onnxruntime as ort
import sounddevice as sd 
import numpy as np
import librosa 
import csv
from scipy.io.wavfile import write
import time 






device = 1
duration = 3
threshold = 0.7
sample_rate = int(sd.query_devices(device)["default_samplerate"])
target_sample_rate = 16000
cooldown = 5
last_detection = None

session = ort.InferenceSession(
    "models/yamnet.onnx",
    providers=["CPUExecutionProvider"]
)

labels = {}

with open("models/yamnet_class_map.csv", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        labels[int(row["index"])] = row["display_name"]

#print(sd.query_devices())
#print("Default devices:", sd.default.device)
while True:
    print("Listening...")
    print("Recording...")

    audio = sd.rec(
        frames=duration * sample_rate,
        samplerate = sample_rate,
        channels = 1, 
        dtype = "float32",
        device=device
    )

    sd.wait()
    print("Recording finished")

    audio = audio.flatten()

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

    for index, name in labels.items():
        if name == "Finger snapping":
            print("Finger snapping index:", index)


    for start in range(0, mel.shape[1] - 96 + 1, 48):
        end = start + 96

        part = mel[:, start:end]

        print("Original shape:", part.shape)
        part=part.T
        print("Transposed shape:", part.shape)
        part = np.log(part + 0.001)
        print("Log mel shape:", part.shape)
        part = part.reshape(1,1,96,64)
        print("Final shape:", part.shape)

        results = session.run(
        None,
        {"audio": part}
        )

        
        scores = results[0]

        flat_scores = scores.flatten()
        probabilities = 1 / (1 + np.exp(-np.clip(flat_scores, -80, 80)))
        snapping_score = probabilities[57]
        clapping_score = probabilities[58]

        print("Finger snapping score:", snapping_score)
        if snapping_score >= threshold:
            current_time = time.monotonic()

            if last_detection is None or current_time - last_detection >= cooldown:
                print("Finger snapping detected!")
                print("Command activated!")
                last_detection = current_time
            else:
              print("Cooldown active")
        else:
            print("No snapping detected")

        print("Clapping score:", clapping_score)
        if clapping_score >= threshold:
            print("Clapping detected!")
        else:
            print("No clapping detected")

        sorted_indices = np.argsort(flat_scores)
        top5 = sorted_indices[-5:][::-1]
        print("\n Audio segment:", start, "-", end)
        print("Top 5 detected sounds:")

        for index in top5:
            print(labels[index], probabilities[index])
    
            
        print("Start:", start)
        print("End:", end)
        print("Scores shape:", scores.shape)


