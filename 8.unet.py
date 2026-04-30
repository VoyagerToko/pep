# LGG MRI Segmentation Dataset
import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split

# -------------------------
# CONFIG
# -------------------------
IMG_SIZE = 128
BATCH = 8
EPOCHS = 10
DATA_PATH = "dataset"   # <-- YOU SET THIS

# -------------------------
# LOAD DATA
# -------------------------
images, masks = [], []

for folder in os.listdir(DATA_PATH):
    folder_path = os.path.join(DATA_PATH, folder)

    if not os.path.isdir(folder_path):
        continue

    for file in os.listdir(folder_path):

        if file.endswith(".tif") and "_mask" not in file:
            img_path = os.path.join(folder_path, file)
            mask_path = img_path.replace(".tif", "_mask.tif")

            if not os.path.exists(mask_path):
                continue

            # Image
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0

            # Mask
            mask = cv2.imread(mask_path, 0)
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
            mask = (mask > 127).astype(np.float32)

            images.append(img)
            masks.append(mask)

X = np.array(images, dtype=np.float32)
Y = np.array(masks, dtype=np.float32)
Y = np.expand_dims(Y, axis=-1)

print("Data Loaded:", X.shape)

# -------------------------
# TRAIN TEST SPLIT
# -------------------------
X_train, X_val, Y_train, Y_val = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# -------------------------
# SIMPLE U-NET MODEL
# -------------------------
def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    return x

def encoder(x, f):
    c = conv_block(x, f)
    p = layers.MaxPooling2D((2,2))(c)
    return c, p

def decoder(x, skip, f):
    x = layers.Conv2DTranspose(f, (2,2), strides=2, padding="same")(x)
    x = layers.concatenate([x, skip])
    x = conv_block(x, f)
    return x

# Build Model
inputs = layers.Input((IMG_SIZE, IMG_SIZE, 3))

c1, p1 = encoder(inputs, 32)
c2, p2 = encoder(p1, 64)
c3, p3 = encoder(p2, 128)

b1 = conv_block(p3, 256)

d1 = decoder(b1, c3, 128)
d2 = decoder(d1, c2, 64)
d3 = decoder(d2, c1, 32)

outputs = layers.Conv2D(1, 1, activation="sigmoid")(d3)

model = Model(inputs, outputs)

# -------------------------
# IoU METRIC
# -------------------------
def iou(y_true, y_pred):
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + 1e-7) / (union + 1e-7)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="binary_crossentropy",
    metrics=[iou]
)

model.summary()

# -------------------------
# TRAIN
# -------------------------
history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=EPOCHS,
    batch_size=BATCH
)

# -------------------------
# PREDICT
# -------------------------
pred = model.predict(X_val[:3])

# -------------------------
# SHOW RESULTS
# -------------------------
for i in range(3):
    plt.figure(figsize=(10,3))

    plt.subplot(1,3,1)
    plt.imshow(X_val[i])
    plt.title("Image")
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.imshow(Y_val[i].squeeze(), cmap="gray")
    plt.title("Mask")
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.imshow(pred[i].squeeze(), cmap="gray")
    plt.title("Prediction")
    plt.axis("off")

    plt.show()