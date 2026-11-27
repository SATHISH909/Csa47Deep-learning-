
import numpy as np
from sklearn.neural_network import MLPClassifier

# XOR input and output
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

# Create neural network
model = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation='tanh',
    solver='lbfgs',
    max_iter=2000,
    random_state=42
)

# Train model
model.fit(X, y)

# Predict output
print("XOR Output:")
print(model.predict(X))
