
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

temp = np.array([25, 26, 27, 28, 29, 30, 31, 32, 33, 34])

X = np.array([temp[i:i+3] for i in range(7)])
y = np.array([temp[i+3] for i in range(7)])

X = X.reshape(7, 3, 1)

model = Sequential([
    SimpleRNN(16, activation='tanh', input_shape=(3, 1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=100, verbose=0)

test = np.array([32, 33, 34]).reshape(1, 3, 1)
prediction = model.predict(test)

print("Next Temperature:", prediction[0][0])
