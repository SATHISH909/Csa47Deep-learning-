
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error

np.random.seed(42)

# Generate sample stock price data
prices = 100 + np.cumsum(np.random.randn(200))

X, y = [], []
for i in range(len(prices)-5):
    X.append(prices[i:i+5])
    y.append(prices[i+5])

X = np.array(X).reshape(-1, 5, 1)
y = np.array(y)

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = Sequential([
    SimpleRNN(32, activation='tanh',
              input_shape=(5, 1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=20,
          batch_size=16, verbose=0)

pred = model.predict(X_test).flatten()

print("Actual Prices:", y_test[:5])
print("Predicted Prices:", pred[:5])
print("MAE:", mean_absolute_error(y_test, pred))
print("MSE:", mean_squared_error(y_test, pred))
