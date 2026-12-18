"""Download MNIST through Keras, train a small CNN, and save it for app.py."""
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

Path("models").mkdir(exist_ok=True)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32")[..., None] / 255.0
x_test = x_test.astype("float32")[..., None] / 255.0

model = models.Sequential([
    layers.Input((28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.25),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, validation_split=0.1, epochs=5, batch_size=128)
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"MNIST test accuracy: {accuracy:.2%}")
model.save("models/handwriting.keras")
print("Saved model to models/handwriting.keras")
