import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ------------------------------
# Original training data (y = x)
# ------------------------------
x = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([1, 2, 3, 4, 5])  # Perfect line: y = x

# ------------------------------
# Train the model
# ------------------------------
model = LinearRegression()
model.fit(x, y)

# Predict on training data
y_pred = model.predict(x)

# ------------------------------
# Predict on new values
# ------------------------------
new_x = np.array([7, 9, 12]).reshape(-1, 1)
new_y = model.predict(new_x)

# ------------------------------
# Extended line for plotting full prediction
# ------------------------------
all_x = np.array([1, 2, 3, 4, 5, 7, 9, 12]).reshape(-1, 1)
all_y = model.predict(all_x)

# ------------------------------
# Plotting
# ------------------------------
plt.figure(figsize=(8, 6))

# Original data points
plt.scatter(x, y, color="red", label="Original Data")

# Fitted line (based on training data)
plt.plot(x, y_pred, color="cyan", label="Fitted Line (x=1 to 5)")

# New prediction points
plt.scatter(new_x, new_y, color="blue", label="New Predicted Points", marker='x', s=100)

# Predicted line extension (for full range)
plt.plot(all_x, all_y, color="green", linestyle='--', label="Extended Prediction Line")

# Final touches
plt.title("Linear Regression with New Predictions")
plt.xlabel("X values")
plt.ylabel("Predicted Y")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
