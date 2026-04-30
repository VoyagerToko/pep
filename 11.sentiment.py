#twitter-entity-sentiment-analysis/twitter_training.csv
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------
# LOAD DATA (MANUAL PATH)
# -------------------------
DATA_PATH = "dataset/twitter_training.csv"

df = pd.read_csv(DATA_PATH, header=None)
df.columns = ["id", "entity", "sentiment", "text"]

# Keep only needed columns
df = df[['text', 'sentiment']]
df.dropna(inplace=True)

# Take smaller data (optional)
df = df.sample(10000, random_state=42)

# -------------------------
# CLEAN DATA
# -------------------------
# Remove Irrelevant
df = df[df['sentiment'] != 'Irrelevant']

# Convert labels to numbers
sentiment_map = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2
}
df['sentiment'] = df['sentiment'].map(sentiment_map)

# -------------------------
# TEXT → NUMBERS
# -------------------------
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(df['text'])

sequences = tokenizer.texts_to_sequences(df['text'])

# Padding
X = pad_sequences(sequences, maxlen=50)
y = df['sentiment'].values

# -------------------------
# TRAIN TEST SPLIT
# -------------------------
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -------------------------
# BUILD MODEL
# -------------------------
model = Sequential()

model.add(Embedding(input_dim=5000, output_dim=32, input_length=50))
model.add(LSTM(32))
model.add(Dense(3, activation='softmax'))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------
# TRAIN
# -------------------------
history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# -------------------------
# RESULTS
# -------------------------
print("Final Training Accuracy:", history.history['accuracy'][-1])
print("Final Validation Accuracy:", history.history['val_accuracy'][-1])