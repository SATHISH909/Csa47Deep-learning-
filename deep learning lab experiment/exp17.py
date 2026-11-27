
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

# Student dataset
np.random.seed(42)
X = np.random.rand(100, 3) * 100
y = 0.4 * X[:, 0] + 0.3 * X[:, 1] + 0.3 * X[:, 2]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create neural network
model = MLPRegressor(
    hidden_layer_sizes=(100, 100),
    max_iter=2000,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# Calculate errors
train_error = mean_squared_error(y_train, train_pred)
test_error = mean_squared_error(y_test, test_pred)

print("Training Error:", train_error)
print("Testing Error:", test_error)

# Analyse overfitting
if test_error > train_error * 1.5:
    print("Overfitting detected")
else:
    print("No significant overfitting detected")

# Plot errors
plt.bar(["Training Error", "Testing Error"],
        [train_error, test_error])
plt.ylabel("Mean Squared Error")
plt.title("Training vs Testing Error")
plt.show()
