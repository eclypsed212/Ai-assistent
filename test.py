import os
import sounddevice as sd
import numpy as np


duration = 1


sample_rate = 44100

while True:
    print("Listening...")

    audio = sd.rec(
    frames=duration * sample_rate,
    samplerate=sample_rate,
    channels=1,
    device=14
    )

    sd.wait()

    volume = np.max(np.abs(audio))
    threshold = 0.8

    if volume > threshold:
        print("Clap detected!")
        os.startfile("steam://rungameid/570")
        break
    else:
       print("No clap detected!")
   
    print(volume)

