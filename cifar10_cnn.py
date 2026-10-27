
# CIFAR-10 Image Classification using CNN

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models

# Step 1: Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.cifar10.load_data()
)

# Step 2: Normalize the images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Step 3: Define class names
class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Step 4: Build the CNN model
model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    layers.Conv2D(32, (3, 3),
                  activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3),
                  activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

# Step 5: Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Step 6: Display model architecture
model.summary()

# Step 7: Train the model
model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

# Step 8: Evaluate the model
loss, accuracy = model.evaluate(
    x_test, y_test, verbose=0
)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# Step 9: Predict one test image
index = 0
prediction = model.predict(
    x_test[index:index + 1], verbose=0
)

predicted_label = np.argmax(prediction[0])
actual_label = int(y_test[index][0])

print("Predicted class:", class_names[predicted_label])
print("Actual class:", class_names[actual_label])

# Step 10: Display the image
plt.imshow(x_test[index])
plt.title(
    "Predicted: " + class_names[predicted_label]
    + "\nActual: " + class_names[actual_label]
)
plt.axis("off")
plt.show()
