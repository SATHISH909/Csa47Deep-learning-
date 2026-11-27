
import numpy as np

# Input and target
X = np.array([[0.5, 0.8]])
y = np.array([[1.0]])

# Initialize weights
W1 = np.random.rand(2, 2)
W2 = np.random.rand(2, 1)

lr = 0.1

# Forward propagation
h = 1 / (1 + np.exp(-np.dot(X, W1)))
output = 1 / (1 + np.exp(-np.dot(h, W2)))

# Calculate error
error = y - output

# Backpropagation
d2 = error * output * (1 - output)
d1 = np.dot(d2, W2.T) * h * (1 - h)

# Update weights
W2 += lr * np.dot(h.T, d2)
W1 += lr * np.dot(X.T, d1)

print("Predicted Output:", output)
print("Error:", error)
print("Updated W1:", W1)
print("Updated W2:", W2)
