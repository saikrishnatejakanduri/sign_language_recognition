
import numpy as np

file = "data/dataset/HELLO/sample_001.npy"
data = np.load(file)

print("Shape:", data.shape)
print("Minimum:", data.min())
print("Maximum:", data.max())
print("Mean:", data.mean())
print("First frame:")
print(data[0])

print("Non-zero hand frames:",
      np.sum(np.any(data[:, :126] != 0, axis=1)))
