
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import GRU, Dense

# Temperature, Humidity and Pressure
data = np.array([
    [25, 60, 1010],
    [26, 62, 1012],
    [27, 65, 1011],
    [28, 63, 1013],
    [29, 66, 1014],
    [30, 68, 1012],
    [31, 70, 1015],
    [32, 72, 1016]
], dtype=float)

X = np.array([data[i:i+3] for i in range(5)])
y = data[3:]

model = Sequential([
    GRU(32, input_shape=(3, 3)),
    Dense(3)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=100, verbose=0)

prediction = model.predict(X[:1])

print("Predicted Temperature, Humidity, Pressure:")
print(prediction[0])
