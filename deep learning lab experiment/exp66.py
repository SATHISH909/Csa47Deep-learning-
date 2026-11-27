
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, Dense

data = np.sin(np.arange(200) * 0.1)

X = np.array([data[i:i+20] for i in range(170)])
y = np.array([data[i+20] for i in range(170)])

X = X.reshape(-1, 20, 1)

for name, layer in [
    ("RNN", SimpleRNN(32)),
    ("LSTM", LSTM(32))
]:
    model = Sequential([
        layer,
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=10, batch_size=16, verbose=0)

    loss = model.evaluate(X, y, verbose=0)
    print(name, "MSE:", round(loss, 4))
