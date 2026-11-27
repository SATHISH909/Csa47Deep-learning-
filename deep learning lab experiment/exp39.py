
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

img = np.array([
    [1, 2, 3, 0, 1],
    [4, 5, 6, 1, 2],
    [7, 8, 9, 2, 3],
    [1, 2, 3, 4, 5],
    [4, 5, 6, 7, 8]
])

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

conv = convolve2d(img, kernel, mode='valid')

max_pool = np.array([
    [np.max(conv[i:i+2, j:j+2])
     for j in range(0, conv.shape[1]-1, 2)]
    for i in range(0, conv.shape[0]-1, 2)
])

print("Convolution:\n", conv)
print("Max Pooling:\n", max_pool)

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Input Image")

plt.subplot(1, 3, 2)
plt.imshow(conv, cmap='gray')
plt.title("Convolution")

plt.subplot(1, 3, 3)
plt.imshow(max_pool, cmap='gray')
plt.title("Max Pooling")

plt.show()
