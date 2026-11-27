
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = np.array([100, 110, 120, 115, 130, 140,
                 135, 150, 160, 155, 170, 180],
                dtype=float)

X = np.array([data[i:i+3] for i in range(9)])
y = np.array([data[i+3] for i in range(9)])
X = X.reshape(-1, 3, 1)

model = Sequential([
    SimpleRNN(16, input_shape=(3, 1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=100, verbose=0)

pred = model.predict(X).flatten()

mse = mean_squared_error(y, pred)

print("MAE:", mean_absolute_error(y, pred))
print("MSE:", mse)
print("RMSE:", np.sqrt(mse))
