
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# BASIC RNN USING NUMPY
# --------------------------------------------------

np.random.seed(42)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

INPUT_SIZE = 3
HIDDEN_SIZE = 5
OUTPUT_SIZE = 2
SEQUENCE_LENGTH = 10


# --------------------------------------------------
# 2. INITIALIZE RNN WEIGHTS
# --------------------------------------------------

Wxh = np.random.randn(
    HIDDEN_SIZE,
    INPUT_SIZE
) * 0.1

Whh = np.random.randn(
    HIDDEN_SIZE,
    HIDDEN_SIZE
) * 0.1

Why = np.random.randn(
    OUTPUT_SIZE,
    HIDDEN_SIZE
) * 0.1

bh = np.zeros((HIDDEN_SIZE, 1))
by = np.zeros((OUTPUT_SIZE, 1))


# --------------------------------------------------
# 3. CREATE INPUT SEQUENCE
# --------------------------------------------------

X = np.random.randn(
    SEQUENCE_LENGTH,
    INPUT_SIZE
)

print("=" * 50)
print("       BASIC RNN USING NUMPY")
print("=" * 50)

print("\nInput sequence shape:", X.shape)


# --------------------------------------------------
# 4. RNN FORWARD PROPAGATION
# --------------------------------------------------

def rnn_forward(X):

    h = np.zeros((HIDDEN_SIZE, 1))

    hidden_states = []

    print("\nForward propagation started")

    for t in range(len(X)):

        # Convert current input to column vector
        x_t = X[t].reshape(INPUT_SIZE, 1)

        # Calculate hidden state
        h = np.tanh(
            np.dot(Wxh, x_t)
            + np.dot(Whh, h)
            + bh
        )

        hidden_states.append(h.copy())

        print(
            f"Time step {t + 1}: "
            f"Hidden state = {h.flatten()}"
        )

    # Generate final output
    output = np.dot(Why, h) + by

    # Softmax
    exp_output = np.exp(
        output - np.max(output)
    )

    probabilities = (
        exp_output / np.sum(exp_output)
    )

    return probabilities, hidden_states


# --------------------------------------------------
# 5. RUN RNN
# --------------------------------------------------

probabilities, hidden_states = rnn_forward(X)

print("\nFinal output probabilities:")

print(probabilities.flatten())

predicted_class = np.argmax(probabilities)

print("\nPredicted class:", predicted_class)


# --------------------------------------------------
# 6. VISUALIZE HIDDEN STATES
# --------------------------------------------------

hidden_states = np.array([
    h.flatten()
    for h in hidden_states
])

plt.figure(figsize=(10, 6))

plt.imshow(
    hidden_states.T,
    aspect="auto",
    cmap="viridis"
)

plt.colorbar(label="Hidden State Value")

plt.xlabel("Time Step")
plt.ylabel("Hidden Neuron")

plt.title("RNN Hidden State Evolution")

plt.xticks(
    range(SEQUENCE_LENGTH),
    range(1, SEQUENCE_LENGTH + 1)
)

plt.tight_layout()

# Save graph
OUTPUT_PATH = (
    "NumPy_RNN/outputs/hidden_states.png"
)

plt.savefig(
    OUTPUT_PATH,
    dpi=300
)

plt.show()

print("\nHidden state graph saved:", OUTPUT_PATH)


# --------------------------------------------------
# 7. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 50)
print("       BASIC RNN COMPLETED")
print("=" * 50)
