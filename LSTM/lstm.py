# lstm.py
# -*- coding: utf-8 -*-
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
import nltk
from nltk.tokenize import word_tokenize
import numpy as np
import re

# Download NLTK punkt tokenizer if not already
nltk.download('punkt')

# -----------------------------
# 1. Load text data
# -----------------------------
with open("en_US.txt", "r", encoding="utf8") as file:
    lines = file.readlines()

print("The First Line:", lines[0].strip())
print("The Last Line:", lines[-1].strip())

# For testing, reduce dataset to first 1000 lines
lines = lines[:1000]

# -----------------------------
# 2. Clean and tokenize
# -----------------------------
data = ' '.join(lines)
cleaned = re.sub(r'\W+', ' ', data).lower()
tokens = word_tokenize(cleaned)

# -----------------------------
# 3. Create sequences
# -----------------------------
train_len = 4  # number of words in input + 1 output
text_sequences = []
for i in range(train_len, len(tokens)):
    seq = tokens[i-train_len:i]
    text_sequences.append(seq)

# -----------------------------
# 4. Tokenize sequences
# -----------------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts(text_sequences)
sequences = tokenizer.texts_to_sequences(text_sequences)

# -----------------------------
# 5. Pad sequences to fixed length
# -----------------------------
n_sequences = pad_sequences(sequences, maxlen=train_len, padding='pre')

# Split into inputs (X) and target (y)
X = n_sequences[:, :-1]  # first train_len-1 words
y = n_sequences[:, -1]   # last word

# Vocabulary size
vocabulary_size = len(tokenizer.word_index) + 1

# One-hot encode target
y = to_categorical(y, num_classes=vocabulary_size)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Example X[0]:", X[0])
print("Example y[0]:", y[0])

# -----------------------------
# 6. Build LSTM model
# -----------------------------
seq_len = X.shape[1]

model = Sequential()
model.add(Embedding(vocabulary_size, 50, input_length=seq_len))
model.add(LSTM(50, return_sequences=True))
model.add(LSTM(50))
model.add(Dense(50, activation='relu'))
model.add(Dense(vocabulary_size, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print(model.summary())

# -----------------------------
# 7. Train model
# -----------------------------
model.fit(X, y, epochs=10, verbose=1, batch_size=128)

# -----------------------------
# 8. Save model
# -----------------------------
model.save("mymodel3.h5")
print("Model saved as mymodel3.h5")
