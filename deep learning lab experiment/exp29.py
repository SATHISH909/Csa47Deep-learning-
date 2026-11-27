
import numpy as np

# Input values
X = np.array([[0.5, 0.8]])

# Weights and biases
W1 = np.array([[0.2, 0.4], [0.3, 0.5]])
b1 = np.array([0.1, 0.1])

W2 = np.array([[0.6], [0.7]])
b2 = np.array([0.2])

# Hidden layer
hidden = np.maximum(0, np.dot(X, W1) + b1)

# Output layer
output = np.dot(hidden, W2) + b2

print("Hidden Layer Output:", hidden)
print("Final Output:", output)
