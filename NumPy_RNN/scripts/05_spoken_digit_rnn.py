
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# 1. PATHS AND CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "outputs" / "mfcc" / "spoken_digits_mfcc.npz"
OUTPUT_DIR = BASE_DIR / "outputs" / "mfcc"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HIDDEN_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 0.001
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# =====================================================
# 2. LOAD MFCC DATASET
# =====================================================

print("=" * 60)
print("SPOKEN DIGIT RECOGNITION USING NUMPY RNN")
print("=" * 60)

data = np.load(DATA_FILE)

X = data["X"].astype(np.float64)
y = data["y"].astype(np.int64)

lengths = data["lengths"]
train_indices = data["train_indices"]
test_indices = data["test_indices"]

X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]

# Normalize using training data only.
# Ignore padded frames when calculating statistics.

valid_train_frames = np.concatenate([
    X_train[i, :lengths[train_indices[i]], :]
    for i in range(len(X_train))
])

mean = valid_train_frames.mean(axis=0)
std = valid_train_frames.std(axis=0) + 1e-6

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# Restore padding to zero after normalization.
for i in range(len(X_train)):
    X_train[i, lengths[train_indices[i]]:] = 0

for i in range(len(X_test)):
    X_test[i, lengths[test_indices[i]]:] = 0

INPUT_SIZE = X.shape[2]
OUTPUT_SIZE = 10

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Input features:", INPUT_SIZE)
print("Hidden neurons:", HIDDEN_SIZE)
print("Output classes:", OUTPUT_SIZE)

# =====================================================
# 3. INITIALIZE RNN PARAMETERS
# =====================================================

Wxh = np.random.randn(INPUT_SIZE, HIDDEN_SIZE) * 0.05
Whh = np.random.randn(HIDDEN_SIZE, HIDDEN_SIZE) * 0.05
Why = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * 0.05

bh = np.zeros((1, HIDDEN_SIZE))
by = np.zeros((1, OUTPUT_SIZE))

# =====================================================
# 4. SOFTMAX FUNCTION
# =====================================================

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# =====================================================
# 5. RNN FORWARD PASS
# =====================================================

def forward(sequence, valid_length):

    hidden_states = []
    h = np.zeros((1, HIDDEN_SIZE))

    for t in range(valid_length):

        x_t = sequence[t:t+1]

        h = np.tanh(
            x_t @ Wxh +
            h @ Whh +
            bh
        )

        hidden_states.append(h)

    logits = h @ Why + by
    probabilities = softmax(logits)

    cache = hidden_states

    return probabilities, cache


# =====================================================
# 6. LOSS FUNCTION
# =====================================================

def cross_entropy(probabilities, target):

    return -np.log(
        probabilities[0, target] + 1e-12
    )


# =====================================================
# 7. BACKPROPAGATION THROUGH TIME
# =====================================================

def backward(sequence, target, probabilities, cache):

    global Wxh, Whh, Why, bh, by

    dWxh = np.zeros_like(Wxh)
    dWhh = np.zeros_like(Whh)
    dWhy = np.zeros_like(Why)

    dbh = np.zeros_like(bh)
    dby = np.zeros_like(by)

    # Output gradient
    dz = probabilities.copy()
    dz[0, target] -= 1

    last_hidden = cache[-1]

    dWhy = last_hidden.T @ dz
    dby = dz

    dh = dz @ Why.T

    # Backpropagation through time
    for t in reversed(range(len(cache))):

        h = cache[t]

        if t == 0:
            h_previous = np.zeros((1, HIDDEN_SIZE))
        else:
            h_previous = cache[t - 1]

        dtanh = dh * (1 - h ** 2)

        dWxh += sequence[t:t+1].T @ dtanh
        dWhh += h_previous.T @ dtanh
        dbh += dtanh

        dh = dtanh @ Whh.T

    # Gradient clipping
    for gradient in [dWxh, dWhh, dWhy, dbh, dby]:
        np.clip(gradient, -5, 5, out=gradient)

    return dWxh, dWhh, dWhy, dbh, dby


# =====================================================
# 8. TRAINING LOOP
# =====================================================

train_losses = []
train_accuracies = []

print("\nStarting RNN training...\n")

for epoch in range(EPOCHS):

    epoch_loss = 0
    correct = 0

    order = np.random.permutation(len(X_train))

    for index in order:

        sequence = X_train[index]
        target = y_train[index]
        valid_length = int(lengths[train_indices[index]])

        probabilities, cache = forward(
            sequence,
            valid_length
        )

        loss = cross_entropy(
            probabilities,
            target
        )

        gradients = backward(
            sequence[:valid_length],
            target,
            probabilities,
            cache
        )

        # Update weights
        Wxh -= LEARNING_RATE * gradients[0]
        Whh -= LEARNING_RATE * gradients[1]
        Why -= LEARNING_RATE * gradients[2]

        bh -= LEARNING_RATE * gradients[3]
        by -= LEARNING_RATE * gradients[4]

        epoch_loss += loss

        prediction = np.argmax(probabilities)

        if prediction == target:
            correct += 1

    average_loss = epoch_loss / len(X_train)
    accuracy = correct / len(X_train) * 100

    train_losses.append(float(average_loss))
    train_accuracies.append(float(accuracy))

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

# =====================================================
# 9. TESTING
# =====================================================

print("\nEvaluating on test dataset...")

predictions = []

for i in range(len(X_test)):

    valid_length = int(lengths[test_indices[i]])

    probabilities, _ = forward(
        X_test[i],
        valid_length
    )

    predictions.append(
        int(np.argmax(probabilities))
    )

predictions = np.array(predictions)

test_accuracy = accuracy_score(
    y_test,
    predictions
) * 100

cm = confusion_matrix(
    y_test,
    predictions,
    labels=list(range(10))
)

print("\nTEST RESULTS")
print("=" * 40)
print(f"Test Accuracy: {test_accuracy:.2f}%")
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=list(range(10)),
        zero_division=0
    )
)

# =====================================================
# 10. SAVE CONFUSION MATRIX
# =====================================================

plt.figure(figsize=(9, 7))

plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.title("Spoken Digit RNN Confusion Matrix")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")

plt.xticks(range(10))
plt.yticks(range(10))

for i in range(10):
    for j in range(10):
        plt.text(
            j, i, cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rnn_confusion_matrix.png",
    dpi=300
)

plt.close()

# =====================================================
# 11. SAVE TRAINING GRAPHS
# =====================================================

plt.figure(figsize=(8, 5))
plt.plot(train_losses)
plt.title("RNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")
plt.grid(True)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "rnn_training_loss.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(train_accuracies)
plt.title("RNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "rnn_training_accuracy.png",
    dpi=300
)
plt.close()

# =====================================================
# 12. SAVE RESULTS
# =====================================================

results = {
    "model": "NumPy Vanilla RNN",
    "dataset": "Free Spoken Digit Dataset",
    "input_features": INPUT_SIZE,
    "hidden_size": HIDDEN_SIZE,
    "output_classes": OUTPUT_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "test_accuracy": float(test_accuracy),
    "training_loss": train_losses,
    "training_accuracy": train_accuracies,
    "confusion_matrix": cm.tolist()
}

with open(
    OUTPUT_DIR / "spoken_digit_rnn_results.json",
    "w"
) as file:

    json.dump(results, file, indent=4)

print("\nSaved output files:")
print("1. rnn_confusion_matrix.png")
print("2. rnn_training_loss.png")
print("3. rnn_training_accuracy.png")
print("4. spoken_digit_rnn_results.json")

print("\n" + "=" * 60)
print("SPOKEN DIGIT RNN TRAINING COMPLETED")
print("=" * 60)
