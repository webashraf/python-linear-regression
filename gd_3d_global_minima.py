import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# X, Y grid তৈরি
# -------------------------------
x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)
X, Y = np.meshgrid(x, y)

# -------------------------------
# পাহাড়ি loss function (example)
# -------------------------------
Z = np.sin(np.sqrt(X**2 + Y**2)) + 0.5 * np.cos(X) + 0.5 * np.sin(Y)

# -------------------------------
# 3D Plot
# -------------------------------
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(X, Y, Z, cmap='jet', edgecolor='none')

# Labels & Title
ax.set_title('Loss Landscape - Local & Global Minima')
ax.set_xlabel('Parameter m')
ax.set_ylabel('Parameter b')
ax.set_zlabel('Loss')

# Colorbar
fig.colorbar(surf, shrink=0.5, aspect=5)

# -------------------------------
# Minima mark করা
# -------------------------------
# ধরে নিলাম global minima আনুমানিক (-2, 3)
ax.scatter(-2, 3, np.min(Z), color='black', s=50, label='Global Minima')
# local minima আনুমানিক (2, -2)
ax.scatter(2, -2, np.min(Z)+1, color='white', s=50, label='Local Minima')

ax.legend()
plt.show()
