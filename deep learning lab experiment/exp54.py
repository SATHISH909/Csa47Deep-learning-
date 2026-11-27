
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, Dense

data = np.array([10, 12, 14, 16, 18, 20, 22, 24, 26, 28])

X = np.array([data[i:i+3] for i in range(7)])
y = np.array([data[i+3] for i in range(7)])
X = X.reshape(7, 3, 1)

for layer in [SimpleRNN(16), LSTM(16)]:
    model = Sequential([
        layer,
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=100, verbose=0)

    loss = model.evaluate(X, y, verbose=0)
    print(type(layer).__name__, "MSE:", loss)
