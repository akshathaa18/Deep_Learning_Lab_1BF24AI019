
import numpy as np
import json
from pathlib import Path

np.random.seed(42)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_SIZE = 2
HIDDEN_SIZE = 3
OUTPUT_SIZE = 2
SEQUENCE_LENGTH = 4

EPSILON = 1e-5

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# INITIALIZE PARAMETERS
# --------------------------------------------------

parameters = {
    "Wxh": np.random.randn(HIDDEN_SIZE, INPUT_SIZE) * 0.1,
    "Whh": np.random.randn(HIDDEN_SIZE, HIDDEN_SIZE) * 0.1,
    "Why": np.random.randn(OUTPUT_SIZE, HIDDEN_SIZE) * 0.1,
    "bh": np.zeros((HIDDEN_SIZE, 1)),
    "by": np.zeros((OUTPUT_SIZE, 1))
}

X = np.random.randn(SEQUENCE_LENGTH, INPUT_SIZE)
target = 1


# --------------------------------------------------
# SOFTMAX
# --------------------------------------------------

def softmax(z):
    z = z - np.max(z)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)


# --------------------------------------------------
# FORWARD PROPAGATION
# --------------------------------------------------

def forward(params, X):

    h = np.zeros((HIDDEN_SIZE, 1))
    hidden_states = [h]

    for t in range(SEQUENCE_LENGTH):

        x_t = X[t].reshape(INPUT_SIZE, 1)

        h = np.tanh(
            params["Wxh"] @ x_t
            + params["Whh"] @ h
            + params["bh"]
        )

        hidden_states.append(h)

    logits = params["Why"] @ h + params["by"]

    probabilities = softmax(logits)

    return probabilities, hidden_states


# --------------------------------------------------
# LOSS FUNCTION
# --------------------------------------------------

def calculate_loss(params, X, target):

    probabilities, _ = forward(params, X)

    return -np.log(
        probabilities[target, 0] + 1e-12
    )


# --------------------------------------------------
# ANALYTICAL BPTT GRADIENTS
# --------------------------------------------------

def analytical_gradients(params, X, target):

    probabilities, hidden_states = forward(params, X)

    gradients = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    # Output gradient

    dy = probabilities.copy()
    dy[target, 0] -= 1

    gradients["Why"] = dy @ hidden_states[-1].T
    gradients["by"] = dy.copy()

    dh_next = params["Why"].T @ dy

    # Backpropagation through time

    for t in reversed(range(SEQUENCE_LENGTH)):

        h = hidden_states[t + 1]
        h_previous = hidden_states[t]

        x_t = X[t].reshape(INPUT_SIZE, 1)

        dh_raw = (1 - h ** 2) * dh_next

        gradients["Wxh"] += dh_raw @ x_t.T

        gradients["Whh"] += dh_raw @ h_previous.T

        gradients["bh"] += dh_raw

        dh_next = params["Whh"].T @ dh_raw

    return gradients


# --------------------------------------------------
# NUMERICAL GRADIENTS
# --------------------------------------------------

def numerical_gradient(params, X, target, parameter_name):

    parameter = params[parameter_name]

    numerical = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):

        original_value = parameter[index]

        # Positive perturbation

        parameter[index] = original_value + EPSILON

        loss_plus = calculate_loss(params, X, target)

        # Negative perturbation

        parameter[index] = original_value - EPSILON

        loss_minus = calculate_loss(params, X, target)

        # Restore original value

        parameter[index] = original_value

        # Central finite difference

        numerical[index] = (
            loss_plus - loss_minus
        ) / (2 * EPSILON)

    return numerical


# --------------------------------------------------
# COMPARE GRADIENTS
# --------------------------------------------------

print("=" * 60)
print("       NUMERICAL GRADIENT VERIFICATION")
print("=" * 60)

analytical = analytical_gradients(
    parameters,
    X,
    target
)

results = {}

for name in parameters:

    numerical = numerical_gradient(
        parameters,
        X,
        target,
        name
    )

    difference = np.linalg.norm(
        analytical[name] - numerical
    )

    denominator = (
        np.linalg.norm(analytical[name])
        + np.linalg.norm(numerical)
        + 1e-12
    )

    relative_error = difference / denominator

    results[name] = float(relative_error)

    print(f"\nParameter: {name}")

    print("Analytical gradient:")
    print(analytical[name])

    print("Numerical gradient:")
    print(numerical)

    print(f"Relative error: {relative_error:.10e}")


# --------------------------------------------------
# FINAL VERIFICATION
# --------------------------------------------------

maximum_error = max(results.values())

# A small relative error indicates close agreement.

passed = maximum_error < 1e-5

print("\n" + "=" * 60)
print("GRADIENT VERIFICATION SUMMARY")
print("=" * 60)

for name, error in results.items():
    print(f"{name}: {error:.10e}")

print("\nMaximum relative error:", maximum_error)

if passed:
    print("\nRESULT: GRADIENT CHECK PASSED")
else:
    print("\nRESULT: GRADIENT CHECK NEEDS INVESTIGATION")


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_data = {
    "experiment": "RNN Numerical Gradient Verification",
    "method": "Central Finite Difference",
    "epsilon": EPSILON,
    "relative_errors": results,
    "maximum_relative_error": float(maximum_error),
    "passed": bool(passed)
}

with open(
    OUTPUT_DIR / "gradient_check_results.json",
    "w"
) as file:

    json.dump(output_data, file, indent=4)

print("\nResults saved successfully.")

print("\n" + "=" * 60)
print("       GRADIENT CHECK COMPLETED")
print("=" * 60)
