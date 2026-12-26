import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import keras
from keras.datasets import mnist

keras.utils.set_random_seed(42)

learning_rates = [0.001, 0.01, 0.1]
batch_sizes = [16, 32, 64]

parameter_grid = [
    (lr, bs)
    for lr in learning_rates
    for bs in batch_sizes
]

print("Hyperparameter grid:")
for lr, bs in parameter_grid:
    print(f"Learning Rate: {lr}, Batch Size: {bs}")

# Load and preprocess MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Use 10,000 training samples for faster experimentation
x_train = x_train[:10000]
y_train = y_train[:10000]

def train_model(learning_rate, batch_size):

    model = keras.Sequential([
        keras.Input(shape=(28, 28)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        x_train,
        y_train,
        epochs=2,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=0
    )

    loss, accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    return loss, accuracy


results = []

for learning_rate, batch_size in parameter_grid:

    print(
        f"Training: LR={learning_rate}, "
        f"Batch Size={batch_size}"
    )

    loss, accuracy = train_model(
        learning_rate,
        batch_size
    )

    results.append(
        (learning_rate, batch_size, loss, accuracy)
    )


print("\n========== HYPERPARAMETER RESULTS ==========")

print(
    f"{'LR':>8} {'Batch':>6} "
    f"{'Loss':>10} {'Accuracy':>10}"
)

for lr, bs, loss, accuracy in sorted(
    results,
    key=lambda x: x[3],
    reverse=True
):
    print(
        f"{lr:>8} {bs:>6} "
        f"{loss:>10.4f} {accuracy:>10.4f}"
    )

best_result = max(
    results,
    key=lambda x: x[3]
)

print("\n========== BEST MODEL ==========")

print(f"Learning Rate : {best_result[0]}")
print(f"Batch Size    : {best_result[1]}")
print(f"Test Loss     : {best_result[2]:.4f}")
print(f"Test Accuracy : {best_result[3]:.4f}")

print("\nTotal experiments:", len(results))

