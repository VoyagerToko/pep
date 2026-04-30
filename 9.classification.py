import zipfile
import tensorflow as tf
from tensorflow import keras
from keras import layers, Sequential
from keras.applications import VGG16
import matplotlib.pyplot as plt


# 1. Extract Dataset /data/train,test

# -----------------------------
# 2. Load Pretrained Model
# -----------------------------
conv_base = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(150,150,3)
)

conv_base.trainable = False  # freeze base

# -----------------------------
# 3. Build Model
# -----------------------------
model = Sequential([
    conv_base,
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# -----------------------------
# 4. Load Dataset
# -----------------------------
train_ds = keras.utils.image_dataset_from_directory(
    directory="data/train",
    labels="inferred",
    label_mode="int",
    batch_size=32,
    image_size=(150,150)
)

validation_ds = keras.utils.image_dataset_from_directory(
    directory="data/test",
    labels="inferred",
    label_mode="int",
    batch_size=32,
    image_size=(150,150)
)

# -----------------------------
# 5. Normalize Data
# -----------------------------
def process(image, label):
    image = tf.cast(image / 255., tf.float32)
    return image, label

train_ds = train_ds.map(process)
validation_ds = validation_ds.map(process)

# -----------------------------
# 6. Compile Model
# -----------------------------
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# 7. Train Model
# -----------------------------
history = model.fit(
    train_ds,
    epochs=10,
    validation_data=validation_ds
)

# -----------------------------
# 8. Plot Accuracy
# -----------------------------
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='validation')
plt.legend()
plt.title("Accuracy")
plt.show()

# -----------------------------
# 9. Plot Loss
# -----------------------------
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='validation')
plt.legend()
plt.title("Loss")
plt.show()