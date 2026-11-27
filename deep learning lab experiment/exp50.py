
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

text = ("deep learning is interesting. "
        "recurrent neural networks learn patterns. ") * 100

chars = sorted(set(text))
char_to_id = {c: i for i, c in enumerate(chars)}
id_to_char = {i: c for c, i in char_to_id.items()}

seq_len = 40
data = [char_to_id[c] for c in text]

X = np.array([data[i:i+seq_len]
              for i in range(len(data)-seq_len)])
y = np.array([data[i+seq_len]
              for i in range(len(data)-seq_len)])

model = models.Sequential([
    layers.Embedding(len(chars), 32),
    layers.SimpleRNN(64),
    layers.Dense(len(chars), activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy')

model.fit(X, y, epochs=10, batch_size=32)

seed = "deep learning is interesting. recurrent"
generated = seed

for _ in range(100):
    seq = [char_to_id[c] for c in generated[-seq_len:]]
    seq = np.array(seq).reshape(1, -1)
    pred = model.predict(seq, verbose=0)
    next_char = id_to_char[np.argmax(pred)]
    generated += next_char

print("Generated Text:\n", generated)
