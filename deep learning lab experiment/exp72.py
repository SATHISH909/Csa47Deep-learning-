
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import FastICA

# Generate independent signals
np.random.seed(42)
t = np.linspace(0, 8, 1000)

s1 = np.sin(2 * t)
s2 = np.sign(np.sin(3 * t))

S = np.c_[s1, s2]

# Mix the signals
A = np.array([[1, 1], [0.5, 2]])
X = S @ A.T

# Apply ICA
ica = FastICA(n_components=2, random_state=42)
S_ = ica.fit_transform(X)

# Display results
plt.figure(figsize=(10, 6))

plt.subplot(3, 1, 1)
plt.plot(S)
plt.title("Original Signals")

plt.subplot(3, 1, 2)
plt.plot(X)
plt.title("Mixed Signals")

plt.subplot(3, 1, 3)
plt.plot(S_)
plt.title("Separated Signals using ICA")

plt.tight_layout()
plt.show()

print("ICA Signal Separation Completed")
