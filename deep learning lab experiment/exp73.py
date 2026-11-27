
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import FastICA

# Generate two sample voice-like signals
np.random.seed(42)
t = np.linspace(0, 5, 1000)

voice1 = np.sin(2 * np.pi * 3 * t)
voice2 = np.sin(2 * np.pi * 7 * t)

S = np.c_[voice1, voice2]

# Mix the signals
A = np.array([[1, 0.5], [0.5, 1]])
mixed = S @ A.T

# Apply ICA
ica = FastICA(n_components=2, random_state=42)
separated = ica.fit_transform(mixed)

# Calculate correlation
correlation1 = abs(np.corrcoef(voice1, separated[:, 0])[0, 1])
correlation2 = abs(np.corrcoef(voice2, separated[:, 1])[0, 1])

print("Voice 1 Correlation:", round(correlation1, 3))
print("Voice 2 Correlation:", round(correlation2, 3))

# Plot signals
plt.figure(figsize=(10, 6))

plt.subplot(3, 1, 1)
plt.plot(S)
plt.title("Original Voice Signals")

plt.subplot(3, 1, 2)
plt.plot(mixed)
plt.title("Mixed Voice Signals")

plt.subplot(3, 1, 3)
plt.plot(separated)
plt.title("ICA Separated Signals")

plt.tight_layout()
plt.show()
