
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

np.random.seed(42)

INPUT_SIZE = 3
HIDDEN_SIZE = 12
OUTPUT_SIZE = 2

SEQUENCE_LENGTH = 8
TRAIN_SAMPLES = 800
TEST_SAMPLES = 200

EPOCHS = 40
LEARNING_RATE = 0.05


# --------------------------------------------------
# 2. OUTPUT DIRECTORY
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 3. GENERATE SEQUENCE DATASET
# --------------------------------------------------

def generate_dataset(samples):

    X = np.random.randn(
        samples,
        SEQUENCE_LENGTH,
        INPUT_SIZE
    )

    # Binary classification:
    # Class 1 if sum of first input feature > 0
    # Otherwise class 0

    y = (
        np.sum(X[:, :, 0], axis=1) > 0
    ).astype(int)

    return X, y


X_train, y_train = generate_dataset(TRAIN_SAMPLES)
X_test, y_test = generate_dataset(TEST_SAMPLES)


# --------------------------------------------------
# 4. INITIALIZE RNN PARAMETERS
# --------------------------------------------------

Wxh = np.random.randn(
    HIDDEN_SIZE, INPUT_SIZE
) * 0.1

Whh = np.random.randn(
    HIDDEN_SIZE, HIDDEN_SIZE
) * 0.1

Why = np.random.randn(
    OUTPUT_SIZE, HIDDEN_SIZE
) * 0.1

bh = np.zeros((HIDDEN_SIZE, 1))
by = np.zeros((OUTPUT_SIZE, 1))


# --------------------------------------------------
# 5. SOFTMAX FUNCTION
# --------------------------------------------------

def softmax(z):

    z = z - np.max(z)

    exp_z = np.exp(z)

    return exp_z / np.sum(exp_z)


# --------------------------------------------------
# 6. FORWARD PROPAGATION
# --------------------------------------------------

def forward(x):

    h = np.zeros((HIDDEN_SIZE, 1))

    hidden_states = [h]

    # Process sequence one time step at a time

    for t in range(SEQUENCE_LENGTH):

        x_t = x[t].reshape(INPUT_SIZE, 1)

        h = np.tanh(
            Wxh @ x_t
            + Whh @ h
            + bh
        )

        hidden_states.append(h)

    # Final hidden state generates prediction

    logits = Why @ h + by

    probabilities = softmax(logits)

    return probabilities, hidden_states


# --------------------------------------------------
# 7. BACKPROPAGATION THROUGH TIME
# --------------------------------------------------

def backward(x, target, probabilities, hidden_states):

    global Wxh, Whh, Why, bh, by

    # Initialize gradients

    dWxh = np.zeros_like(Wxh)
    dWhh = np.zeros_like(Whh)
    dWhy = np.zeros_like(Why)

    dbh = np.zeros_like(bh)
    dby = np.zeros_like(by)

    # Output layer gradient

    dy = probabilities.copy()

    dy[target, 0] -= 1

    dWhy += dy @ hidden_states[-1].T
    dby += dy

    # Gradient passed to final hidden state

    dh_next = Why.T @ dy

    # Move backwards through time

    for t in reversed(range(SEQUENCE_LENGTH)):

        h = hidden_states[t + 1]
        h_previous = hidden_states[t]

        x_t = x[t].reshape(INPUT_SIZE, 1)

        # Derivative of tanh

        dh_raw = (
            1 - h ** 2
        ) * dh_next

        # Weight gradients

        dWxh += dh_raw @ x_t.T

        dWhh += dh_raw @ h_previous.T

        dbh += dh_raw

        # Pass gradient to previous hidden state

        dh_next = Whh.T @ dh_raw

    gradients = {
        "Wxh": dWxh,
        "Whh": dWhh,
        "Why": dWhy,
        "bh": dbh,
        "by": dby
    }

    return gradients


# --------------------------------------------------
# 8. LOSS FUNCTION
# --------------------------------------------------

def cross_entropy(probabilities, target):

    return -np.log(
        probabilities[target, 0] + 1e-12
    )


# --------------------------------------------------
# 9. TRAINING
# --------------------------------------------------

print("=" * 60)
print("       RNN BACKPROPAGATION THROUGH TIME")
print("=" * 60)

print("\nTraining samples:", TRAIN_SAMPLES)
print("Testing samples:", TEST_SAMPLES)

loss_history = []
accuracy_history = []

for epoch in range(EPOCHS):

    total_loss = 0

    indices = np.random.permutation(TRAIN_SAMPLES)

    for index in indices:

        x = X_train[index]
        target = y_train[index]

        # Forward propagation

        probabilities, hidden_states = forward(x)

        loss = cross_entropy(
            probabilities,
            target
        )

        total_loss += loss

        # Backward propagation through time

        gradients = backward(
            x,
            target,
            probabilities,
            hidden_states
        )

        # Gradient clipping

        for key in gradients:

            np.clip(
                gradients[key],
                -5,
                5,
                out=gradients[key]
            )

        # Update parameters

        Wxh -= LEARNING_RATE * gradients["Wxh"]
        Whh -= LEARNING_RATE * gradients["Whh"]
        Why -= LEARNING_RATE * gradients["Why"]

        bh -= LEARNING_RATE * gradients["bh"]
        by -= LEARNING_RATE * gradients["by"]

    average_loss = total_loss / TRAIN_SAMPLES

    loss_history.append(average_loss)

    # Training accuracy

    correct = 0

    for i in range(TRAIN_SAMPLES):

        probabilities, _ = forward(X_train[i])

        prediction = np.argmax(probabilities)

        if prediction == y_train[i]:
            correct += 1

    accuracy = 100 * correct / TRAIN_SAMPLES

    accuracy_history.append(accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {average_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )


# --------------------------------------------------
# 10. TESTING
# --------------------------------------------------

correct = 0

for i in range(TEST_SAMPLES):

    probabilities, _ = forward(X_test[i])

    prediction = np.argmax(probabilities)

    if prediction == y_test[i]:
        correct += 1

test_accuracy = 100 * correct / TEST_SAMPLES

print("\nTest Accuracy:", round(test_accuracy, 2), "%")


# --------------------------------------------------
# 11. SAVE RESULTS
# --------------------------------------------------

results = {
    "model": "NumPy RNN with BPTT",
    "training_samples": TRAIN_SAMPLES,
    "testing_samples": TEST_SAMPLES,
    "epochs": EPOCHS,
    "test_accuracy": round(test_accuracy, 2)
}

import json

with open(
    OUTPUT_DIR / "bptt_results.json",
    "w"
) as file:

    json.dump(results, file, indent=4)


# --------------------------------------------------
# 12. VISUALIZE TRAINING LOSS
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    loss_history,
    marker="o"
)

plt.xlabel("Epoch")
plt.ylabel("Average Training Loss")

plt.title("RNN Training Loss using BPTT")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "bptt_training_loss.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. VISUALIZE TRAINING ACCURACY
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    accuracy_history,
    marker="o"
)

plt.xlabel("Epoch")
plt.ylabel("Training Accuracy (%)")

plt.title("RNN Training Accuracy using BPTT")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "bptt_training_accuracy.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. COMPLETION
# --------------------------------------------------

print("\nResults saved successfully.")

print("Loss graph: bptt_training_loss.png")
print("Accuracy graph: bptt_training_accuracy.png")

print("\n" + "=" * 60)
print("       BPTT IMPLEMENTATION COMPLETED")
print("=" * 60)
