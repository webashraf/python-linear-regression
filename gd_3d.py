import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Dummy data (y = 2x + 1)
# -------------------------------
x = np.array([1, 2, 3, 4, 5], dtype=float)
y = 2 * x + 1

# -------------------------------
# Initialize parameters
# -------------------------------
m = 0.0
b = 0.0
lr = 0.01
epochs = 200
n = len(x)

# History
m_history = []
b_history = []
loss_history = []

# -------------------------------
# Gradient Descent
# -------------------------------
for i in range(epochs):
    y_pred = m * x + b
    error = y_pred - y

    dm = (2/n) * np.dot(error, x)
    db = (2/n) * np.sum(error)

    m -= lr * dm
    b -= lr * db

    m_history.append(m)
    b_history.append(b)
    loss_history.append(np.mean(error**2))

# -------------------------------
# 3D Plot (পাহাড় স্টাইল)
# -------------------------------
fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

epochs_range = np.arange(1, epochs+1)

# Surface-এর জন্য meshgrid বানানো
E, M = np.meshgrid(epochs_range, m_history)
B, _ = np.meshgrid(b_history, m_history)

# Loss কে height হিসেবে ব্যবহার করা
Loss_surface = np.array(loss_history).reshape(-1, 1) + np.zeros_like(M)

surf = ax.plot_surface(E, M, Loss_surface, cmap='viridis', edgecolor='none')

ax.set_title("3D Parameter Update Landscape (পাহাড় স্টাইল)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Slope (m)")
ax.set_zlabel("Loss")

fig.colorbar(surf, shrink=0.5, aspect=5)
plt.show()
