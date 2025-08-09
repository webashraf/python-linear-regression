import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Data (y = 2x + 1)
# -----------------------------
x = np.array([1, 2, 3, 4, 5])     # Feature values
y = 2 * x + 1                     # True relation: y = 2x + 1

# -----------------------------
# Step 2: Initialize parameters
# -----------------------------
m = 0        # slope guess
b = 0        # intercept guess
lr = 0.01    # learning rate (α)
epochs = 1000
n = len(x)   # number of samples

# -----------------------------
# Step 3: Gradient Descent
# -----------------------------
for i in range(epochs):
    # Prediction: ŷ = m*x + b
    y_pred = m * x + b

    # Error: (ŷ - y)
    error = y_pred - y

    # Gradient formulas:
    # ∂L/∂m = (2/n) * Σ[(ŷ - y) * x]
    # ∂L/∂b = (2/n) * Σ[(ŷ - y)]
    dm = (2/n) * np.dot(error, x)
    db = (2/n) * np.sum(error)

    # Update parameters
    m -= lr * dm
    b -= lr * db

    # Print every 100 steps
    if i % 100 == 0:
        loss = np.mean(error ** 2)
        print(f"Epoch {i}: m={m:.4f}, b={b:.4f}, Loss={loss:.4f}")

# -----------------------------
# Step 4: Plot
# -----------------------------
y_final = m * x + b
plt.scatter(x, y, color="blue", label="Original Data")
plt.plot(x, y_final, color="red", label="Fitted Line (GD)")
plt.legend()
plt.grid(True)
plt.title("Linear Regression using Gradient Descent")
plt.show()
