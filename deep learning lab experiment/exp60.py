
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

data = np.array([25, 26, 27, 28, 29, 30, 31, 32,
                 33, 34, 35, 36, 37, 38, 39, 40],
                dtype=float)

for length in [3, 5, 7]:
    X, y = [], []

    for i in range(len(data)-length):
        X.append(data[i:i+length])
        y.append(data[i+length])

    X = np.array(X).reshape(-1, length, 1)
    y = np.array(y)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        SimpleRNN(16, input_shape=(length, 1)),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=50, verbose=0)

    loss = model.evaluate(X_test, y_test, verbose=0)
    print("Sequence Length:", length, "MSE:", loss)
