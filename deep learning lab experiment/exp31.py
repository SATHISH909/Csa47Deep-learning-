
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

# House dataset
X = np.array([[1000], [1200], [1500], [1800], [2000]])
y = np.array([20, 25, 30, 35, 40])

# Create neural network
model = MLPRegressor(hidden_layer_sizes=(5,),
                     max_iter=2000,
                     random_state=42)

# Train model
model.fit(X, y)

# Predict prices
pred = model.predict(X)

print("Actual Prices:", y)
print("Predicted Prices:", pred)
print("MSE:", mean_squared_error(y, pred))
