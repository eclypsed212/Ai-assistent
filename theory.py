
import numpy as np

labels = {
    0: "Speech",
    1: "Music",
    2: "Clapping"
}

flat_scores = np.array([0.3, 0.5, 0.9])

top5 = np.array([2, 1, 0])

for index in top5:
    print(labels[index], flat_scores[index])


for start in range(0, 30, 10):
    end = start + 10

    print(start, end)