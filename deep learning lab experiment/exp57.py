
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Dense

data = np.array([10, 12, 14, 16, 18, 20,
                 22, 24, 26, 28, 30, 32], dtype=float)

X = np.array([data[i:i+3] for i in range(9)])
y = np.array([data[i+3] for i in range(9)])
X = X.reshape(9, 3, 1)

for name, layer in [
    ("RNN", SimpleRNN(16)),
    ("LSTM", LSTM(16)),
    ("GRU", GRU(16))
]:
    model = Sequential([layer, Dense(1)])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=100, verbose=0)

    loss = model.evaluate(X, y, verbose=0)
    print(name, "MSE:", round(loss, 4))
