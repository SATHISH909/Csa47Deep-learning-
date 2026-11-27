
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

data = np.array([10, 12, 14, 16, 18, 20, 22, 24])

X = np.array([data[i:i+3] for i in range(5)])
y = np.array([data[i+3] for i in range(5)])

X = X.reshape(5, 3, 1)

model = Sequential([
    SimpleRNN(16, activation='tanh', input_shape=(3, 1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=100, verbose=0)

print("Predicted Value:", model.predict(X[:1])[0][0])
print("Actual Value:", y[0])
