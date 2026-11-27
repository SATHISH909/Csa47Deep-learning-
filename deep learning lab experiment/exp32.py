
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss, accuracy_score

# Transaction dataset
X = np.array([[100], [200], [500], [1000], [1500], [2000]])
y = np.array([0, 0, 0, 1, 1, 1])

# Train neural network
model = MLPClassifier(hidden_layer_sizes=(5,),
                      max_iter=2000,
                      random_state=42)

model.fit(X, y)

# Predict probabilities
prob = model.predict_proba(X)[:, 1]
pred = model.predict(X)

# Calculate binary cross-entropy
print("Binary Cross-Entropy:", log_loss(y, prob))
print("Accuracy:", accuracy_score(y, pred))
print("Predictions:", pred)
