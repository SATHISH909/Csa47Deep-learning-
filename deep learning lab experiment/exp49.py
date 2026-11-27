
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=10000)

x_train = pad_sequences(x_train, maxlen=100)
x_test = pad_sequences(x_test, maxlen=100)

model = models.Sequential([
    layers.Embedding(10000, 32),
    layers.SimpleRNN(32),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=3,
          batch_size=64, validation_split=0.2)

loss, acc = model.evaluate(x_test, y_test)
print("Test Accuracy:", acc)

print("Sentiment:", "Positive" if
      model.predict(x_test[:1])[0][0] > 0.5 else "Negative")
