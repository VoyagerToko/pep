import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, datasets

# Load & normalize data
(x_train, _), (x_test, _) = datasets.cifar100.load_data()
x_train, x_test = x_train/255.0, x_test/255.0

# Add noise
noise = 0.3
x_train_noisy = np.clip(x_train + noise*np.random.randn(*x_train.shape), 0, 1)
x_test_noisy  = np.clip(x_test  + noise*np.random.randn(*x_test.shape), 0, 1)

# Build model (Autoencoder)
inp = layers.Input((32,32,3))

x = layers.Conv2D(64, 3, activation='relu', padding='same')(inp)
x = layers.MaxPooling2D(2, padding='same')(x)

x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
x = layers.MaxPooling2D(2, padding='same')(x)

x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
x = layers.UpSampling2D(2)(x)

x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
x = layers.UpSampling2D(2)(x)

out = layers.Conv2D(3, 3, activation='sigmoid', padding='same')(x)

model = models.Model(inp, out)
model.compile(optimizer='adam', loss='mse')

# Train
model.fit(x_train_noisy, x_train,
          epochs=2, batch_size=128,
          validation_data=(x_test_noisy, x_test))

# Predict
decoded = model.predict(x_test_noisy)

# Show results
n = 5
plt.figure(figsize=(12,5))

for i in range(n):
    plt.subplot(3,n,i+1)
    plt.imshow(x_test_noisy[i]); plt.title("Noisy"); plt.axis("off")

    plt.subplot(3,n,i+1+n)
    plt.imshow(decoded[i]); plt.title("Denoised"); plt.axis("off")

    plt.subplot(3,n,i+1+2*n)
    plt.imshow(x_test[i]); plt.title("Original"); plt.axis("off")

plt.show()