
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import Sequential, layers

text = ("deep learning is interesting. "
        "machine learning is useful. "
        "neural networks learn patterns. ") * 100

tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

sequences = []
for line in text.split('.'):
    seq = tokenizer.texts_to_sequences([line])[0]
    for i in range(2, len(seq)+1):
        sequences.append(seq[:i])

max_len = max(len(s) for s in sequences)
sequences = pad_sequences(sequences, maxlen=max_len)

X = sequences[:, :-1]
y = sequences[:, -1]
vocab = len(tokenizer.word_index) + 1

model = Sequential([
    layers.Embedding(vocab, 16),
    layers.SimpleRNN(32),
    layers.Dense(vocab, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X, y, epochs=10, verbose=0)
loss, accuracy = model.evaluate(X, y, verbose=0)

print("Prediction Accuracy:", accuracy)

seed = "deep learning"
seq = tokenizer.texts_to_sequences([seed])
seq = pad_sequences(seq, maxlen=max_len-1)

pred = model.predict(seq, verbose=0).argmax()
word = next((w for w, i in tokenizer.word_index.items()
             if i == pred), "Unknown")

print("Input:", seed)
print("Next Word:", word)
