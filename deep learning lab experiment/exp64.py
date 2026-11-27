
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

texts = [
    "I love this product",
    "This is very good",
    "Excellent quality",
    "I hate this product",
    "Very bad experience",
    "Worst quality"
]

labels = np.array([1, 1, 1, 0, 0, 0])

tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)

X = pad_sequences(
    tokenizer.texts_to_sequences(texts),
    maxlen=5
)

model = Sequential([
    Embedding(100, 16),
    SimpleRNN(16),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(X, labels, epochs=100, verbose=0)

pred = model.predict(X)

for i in range(len(texts)):
    sentiment = "Positive" if pred[i][0] > 0.5 else "Negative"
    print(texts[i], ":", sentiment)
