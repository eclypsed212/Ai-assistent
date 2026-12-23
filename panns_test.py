import librosa 

import numpy as np

from panns_inference import AudioTagging, labels

audio, sample_rate = librosa.load(
    "clapping.wav",
    sr=32000
)

audio = audio[np.newaxis, :]
print("Audio shape:", audio.shape)

model = AudioTagging(
    checkpoint_path=None,
    device="cpu"
)

scores, embedding = model.inference(audio)
flat_scores = scores[0]
top5 = np.argsort(flat_scores)[-5:][::-1]
print("\nTop 5 detected sounds:")

for index in top5:
    print(labels[index], flat_scores[index])

clapping_index = labels.index("Clapping")

print("Clapping score:", flat_scores[clapping_index])


#541141fa2ee191a88f24a3219fff024e