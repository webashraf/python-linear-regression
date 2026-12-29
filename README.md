# Python Linear Regression

Small, hands-on Python scripts for learning how linear regression works — first with scikit-learn, then by implementing gradient descent from scratch with NumPy, and finally by visualising the loss landscape in 3D with Matplotlib.

This is a learning / practice repository: each script is standalone, uses tiny built-in example data, and opens a plot so you can see what the model is doing.

## What's inside

- **`main.py`** — Fits a scikit-learn `LinearRegression` model on the points `y = x` (x = 1–5), predicts new values (x = 7, 9, 12), and plots the original data, the fitted line, the new prediction points, and the extended prediction line.

- **`gredientDiscent.py`** — Gradient descent from scratch for the relation `y = 2x + 1`. Starts from `m = 0, b = 0`, runs 1,000 epochs at a learning rate of 0.01, prints slope, intercept, and MSE loss every 100 epochs, then plots the fitted line against the data.

- **`gd_3d.py`** — The same gradient-descent idea (200 epochs), recording slope, intercept, and loss history and rendering it as a 3D surface over epoch, slope, and loss.

- **`gd_3d_global_minima.py`** — A 3D loss-landscape illustration built from a sine/cosine surface, with approximate local and global minima marked, to build intuition for why optimisation can get stuck.

## Tech stack

- Python

- NumPy

- Matplotlib

- scikit-learn (only `main.py`)

## Setup

```bash
git clone https://github.com/aliashraftamim/python-linear-regression.git
cd python-linear-regression
pip install numpy matplotlib scikit-learn
```

## Run

Each script runs on its own and opens a Matplotlib window:

```bash
python main.py
python gredientDiscent.py
python gd_3d.py
python gd_3d_global_minima.py
```

## Project structure

```text
.
├── main.py                    # scikit-learn linear regression + prediction plot
├── gredientDiscent.py         # gradient descent from scratch (y = 2x + 1)
├── gd_3d.py                   # 3D view of gradient-descent history
└── gd_3d_global_minima.py     # 3D loss landscape: local vs global minima
```

## Notes

- The data in every script is small, synthetic example data written directly in the code — there is no dataset file and no model persistence.

- The minima marked in `gd_3d_global_minima.py` are illustrative approximations for teaching, not computed optima.
