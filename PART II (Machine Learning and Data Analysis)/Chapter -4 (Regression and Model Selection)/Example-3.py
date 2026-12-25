
"""
Exercise 4-3: Polynomial Regression and Outlier Sensitivity

Objective:
    1. Construct a tenth-degree polynomial design matrix.
    2. Fit temperature data using four regression techniques:
       - Ordinary Least Squares (OLS)
       - Ridge Regression
       - LASSO Regression
       - Elastic Net Regression
    3. Compare polynomial coefficients and fitting errors.
    4. Investigate the effect of a randomly corrupted observation.
    5. Compare the sensitivity of the regression coefficients.

Author: Manoj Solanki
"""

# ==========================================================
# 1. IMPORT REQUIRED LIBRARIES
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.base import clone


# ==========================================================
# 2. CONFIGURATION PARAMETERS
# ==========================================================

DEGREE = 10
ALPHA = 0.1
L1_RATIO = 0.5

MAX_ITER = 100000
TOL = 1e-8

RANDOM_SEED = 42
N_GRID = 2301

rng = np.random.default_rng(RANDOM_SEED)


# ==========================================================
# 3. ORIGINAL TEMPERATURE DATA
# ==========================================================

# Time observations: 24 hours
x = np.arange(1, 25, dtype=float)

# Corresponding temperature observations
y = np.array([
    75, 77, 76, 73, 69, 68, 63, 59,
    57, 55, 54, 52, 50, 50, 49, 49,
    49, 50, 54, 56, 59, 63, 67, 72
], dtype=float)

n = len(x)

# Store the original interval for consistent normalization
x_min = np.min(x)
x_max = np.max(x)


# ==========================================================
# 4. DEFINE REUSABLE FUNCTIONS
# ==========================================================

def normalize(values):
    """
    Transform the original interval [x_min, x_max]
    into the normalized interval [-1, 1].

    z = 2*(x - x_min)/(x_max - x_min) - 1
    """

    return 2 * (values - x_min) / (x_max - x_min) - 1


def design_matrix(values, degree):
    """
    Construct the polynomial Vandermonde matrix.

    X = [1, z, z^2, ..., z^degree]

    Each row corresponds to one observation.
    Each column corresponds to one polynomial power.
    """

    X = np.zeros((len(values), degree + 1))

    for k in range(degree + 1):
        X[:, k] = values**k

    return X


def get_coefficients(model):
    """
    Extract the complete polynomial coefficient vector,
    including the intercept.

    beta = [beta_0, beta_1, ..., beta_degree]
    """

    return np.r_[model.intercept_, model.coef_]


def squared_error(y_true, y_pred):
    """
    Calculate the sum of squared errors (SSE).

    E2 = sum((y_true - y_pred)^2)
    """

    return np.sum((y_true - y_pred)**2)


def fit_models(estimators, X_train, y_train):
    """
    Fit independent copies of all regression estimators.

    clone() preserves the hyperparameters without
    modifying any previously trained model.
    """

    fitted_models = {}

    for name, estimator in estimators.items():

        model = clone(estimator)

        model.fit(X_train, y_train)

        fitted_models[name] = model

    return fitted_models


# ==========================================================
# TASK 1: CONSTRUCTION OF DESIGN MATRIX
# ==========================================================

# Normalize the time observations
z = normalize(x)

# Construct the complete polynomial matrix
X = design_matrix(z, DEGREE)

print("\n" + "=" * 75)
print("TASK 1: POLYNOMIAL DESIGN MATRIX")
print("=" * 75)

print("Matrix shape:", X.shape)
print("Matrix rank:", np.linalg.matrix_rank(X))
print("Condition number:", np.linalg.cond(X))

# Remove the constant column because sklearn estimates
# the intercept separately using fit_intercept=True.
#
# This also prevents regularization of the intercept.

X_fit = X[:, 1:]


# ==========================================================
# TASK 2: DEFINE AND TRAIN REGRESSION MODELS
# ==========================================================

# Dictionary containing the four regression estimators

estimators = {

    # Ordinary least squares: no regularization
    "OLS": LinearRegression(),

    # Ridge regression: L2 regularization
    "Ridge": Ridge(
        alpha=ALPHA
    ),

    # LASSO regression: L1 regularization
    "LASSO": Lasso(
        alpha=ALPHA,
        max_iter=MAX_ITER,
        tol=TOL
    ),

    # Elastic net: combination of L1 and L2 penalties
    "Elastic Net": ElasticNet(
        alpha=ALPHA,
        l1_ratio=L1_RATIO,
        max_iter=MAX_ITER,
        tol=TOL
    )
}

# Train all models on the original temperature data
models = fit_models(estimators, X_fit, y)


# ----------------------------------------------------------
# Extract polynomial coefficients
# ----------------------------------------------------------

coefficients = {}

for name, model in models.items():

    coefficients[name] = get_coefficients(model)


# ----------------------------------------------------------
# Display the coefficient comparison table
# ----------------------------------------------------------

print("\n" + "=" * 85)
print("TASK 2: POLYNOMIAL COEFFICIENTS")
print("=" * 85)

print(
    f"{'Degree':<10}"
    + "".join(f"{name:>18}" for name in models)
)

print("-" * 85)

for k in range(DEGREE + 1):

    print(
        f"{k:<10}"
        + "".join(
            f"{coefficients[name][k]:>18.8f}"
            for name in models
        )
    )


# ==========================================================
# TASK 3: COMPARISON OF ORIGINAL REGRESSION MODELS
# ==========================================================

# Construct a finer grid for smooth visualization
xnew = np.linspace(x_min, x_max, N_GRID)

# Apply exactly the same normalization used during training
znew = normalize(xnew)

# Construct the prediction matrix
Xnew = design_matrix(znew, DEGREE)[:, 1:]


# ----------------------------------------------------------
# Calculate predictions
# ----------------------------------------------------------

predictions = {}
predictions_new = {}

for name, model in models.items():

    # Predictions at the original observation points
    predictions[name] = model.predict(X_fit)

    # Predictions at the finer grid points
    predictions_new[name] = model.predict(Xnew)


# ----------------------------------------------------------
# Compare fitting error, coefficient norm and sparsity
# ----------------------------------------------------------

print("\n" + "=" * 75)
print("TASK 3: REGRESSION MODEL COMPARISON")
print("=" * 75)

print(
    f"{'Method':<15}"
    f"{'E2':>15}"
    f"{'L2 Norm':>15}"
    f"{'Nonzero':>12}"
    f"{'R2 Score':>15}"
)

print("-" * 75)

for name, model in models.items():

    # Sum of squared residuals
    E2 = squared_error(y, predictions[name])

    # L2 norm of penalized coefficients
    # The intercept is excluded.
    L2 = np.linalg.norm(model.coef_)

    # Number of numerically nonzero coefficients
    nonzero = np.count_nonzero(
        np.abs(model.coef_) > 1e-8
    )

    # Coefficient of determination
    R2 = model.score(X_fit, y)

    print(
        f"{name:<15}"
        f"{E2:>15.4f}"
        f"{L2:>15.4f}"
        f"{nonzero:>12}"
        f"{R2:>15.6f}"
    )


# ----------------------------------------------------------
# Plot 1: Comparison of fitted polynomial curves
# ----------------------------------------------------------

plt.figure(figsize=(12, 7))

plt.scatter(
    x, y,
    color="black",
    s=40,
    label="Original data",
    zorder=5
)

for name in models:

    plt.plot(
        xnew,
        predictions_new[name],
        linewidth=2,
        label=name
    )

plt.xlabel("Time (hours)")
plt.ylabel("Temperature")
plt.title("Comparison of Polynomial Regression Methods")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# Plot 2: Comparison of polynomial coefficients
# ----------------------------------------------------------

k = np.arange(DEGREE + 1)

plt.figure(figsize=(12, 6))

for name in models:

    plt.plot(
        k,
        coefficients[name],
        marker="o",
        linewidth=1.5,
        label=name
    )

plt.xlabel("Polynomial degree")
plt.ylabel("Coefficient value")
plt.title("Comparison of Polynomial Coefficients")

plt.xticks(k)
plt.axhline(0, color="black", linewidth=0.8)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================================
# TASK 4: RANDOM DATA CORRUPTION
# ==========================================================

# Create a separate copy to preserve the original data
y_corrupt = y.copy()

# Randomly select one observation
j = rng.integers(0, n)

# Replace the selected temperature with zero
y_corrupt[j] = 0.0

print("\n" + "=" * 75)
print("TASK 4: RANDOM DATA CORRUPTION")
print("=" * 75)

print("Corrupted index:", j)
print("Corrupted time:", x[j])
print("Original temperature:", y[j])
print("Corrupted temperature:", y_corrupt[j])


# ----------------------------------------------------------
# Plot 3: Original and corrupted observations
# ----------------------------------------------------------

plt.figure(figsize=(10, 5))

# Plot all uncorrupted observations
mask = np.arange(n) != j

plt.scatter(
    x[mask],
    y_corrupt[mask],
    color="black",
    label="Uncorrupted observations"
)

# Show the original value of the corrupted observation
plt.scatter(
    x[j],
    y[j],
    facecolors="none",
    edgecolors="blue",
    s=100,
    label="Original value"
)

# Show the corrupted observation
plt.scatter(
    x[j],
    y_corrupt[j],
    color="red",
    marker="x",
    s=120,
    label="Corrupted observation"
)

# Indicate the magnitude of corruption
plt.plot(
    [x[j], x[j]],
    [y[j], y_corrupt[j]],
    "r--",
    alpha=0.5
)

plt.xlabel("Time (hours)")
plt.ylabel("Temperature")
plt.title("Temperature Data with a Random Outlier")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================================
# TASK 5: REFIT MODELS USING CORRUPTED DATA
# ==========================================================

# The design matrix remains unchanged because
# only the temperature observations are corrupted.

models_corrupt = fit_models(
    estimators,
    X_fit,
    y_corrupt
)

# Extract corrupted coefficients and predictions
coefficients_corrupt = {}
predictions_corrupt = {}
predictions_corrupt_new = {}

for name, model in models_corrupt.items():

    coefficients_corrupt[name] = get_coefficients(model)

    predictions_corrupt[name] = model.predict(X_fit)

    predictions_corrupt_new[name] = model.predict(Xnew)


# ----------------------------------------------------------
# Compare original, corrupted and recovery errors
# ----------------------------------------------------------

print("\n" + "=" * 85)
print("TASK 5: OUTLIER SENSITIVITY ANALYSIS")
print("=" * 85)

print(
    f"{'Method':<15}"
    f"{'Original E2':>17}"
    f"{'Corrupted E2':>17}"
    f"{'Recovery E2':>17}"
    f"{'Delta E2':>17}"
)

print("-" * 85)

for name in models:

    # Error of original model against original data
    E_original = squared_error(
        y,
        predictions[name]
    )

    # Error of corrupted model against corrupted data
    E_corrupt = squared_error(
        y_corrupt,
        predictions_corrupt[name]
    )

    # Error of corrupted model against original data
    E_recovery = squared_error(
        y,
        predictions_corrupt[name]
    )

    # Change in recovery error relative to the clean fit
    delta_E2 = E_recovery - E_original

    print(
        f"{name:<15}"
        f"{E_original:>17.4f}"
        f"{E_corrupt:>17.4f}"
        f"{E_recovery:>17.4f}"
        f"{delta_E2:>17.4f}"
    )


# ----------------------------------------------------------
# Plot 4: Original vs corrupted regression models
# ----------------------------------------------------------

# Create the figure only once, outside the loop
fig, axs = plt.subplots(
    2, 2,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

for ax, name in zip(axs.ravel(), models):

    # Original temperature observations
    ax.scatter(
        x, y,
        color="black",
        s=30,
        label="Original data"
    )

    # Corrupted observation
    ax.scatter(
        x[j],
        y_corrupt[j],
        color="red",
        marker="x",
        s=100,
        label="Outlier"
    )

    # Model trained on original data
    ax.plot(
        xnew,
        predictions_new[name],
        color="blue",
        linewidth=2,
        label="Original model"
    )

    # Model trained on corrupted data
    ax.plot(
        xnew,
        predictions_corrupt_new[name],
        color="red",
        linestyle="--",
        linewidth=2,
        label="Corrupted model"
    )

    ax.set_title(name)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Temperature")

    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Effect of an Outlier on Regression Models",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ==========================================================
# TASK 6: COEFFICIENT AND PREDICTION SENSITIVITY
# ==========================================================

print("\n" + "=" * 75)
print("TASK 6: MODEL SENSITIVITY")
print("=" * 75)

print(
    f"{'Method':<15}"
    f"{'Coefficient Change':>25}"
    f"{'Prediction RMSE':>25}"
)

print("-" * 75)

coefficient_changes = {}
prediction_changes = {}

for name in models:

    # Difference between original and corrupted coefficients
    delta_beta = (
        coefficients_corrupt[name]
        - coefficients[name]
    )

    # Euclidean norm of coefficient change
    coefficient_changes[name] = np.linalg.norm(delta_beta)

    # RMS change between the original and corrupted curves
    prediction_changes[name] = np.sqrt(
        np.mean(
            (
                predictions_corrupt_new[name]
                - predictions_new[name]
            )**2
        )
    )

    print(
        f"{name:<15}"
        f"{coefficient_changes[name]:>25.6f}"
        f"{prediction_changes[name]:>25.6f}"
    )


# ----------------------------------------------------------
# Plot 5: Coefficient sensitivity
# ----------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    list(coefficient_changes.keys()),
    list(coefficient_changes.values())
)

plt.yscale("log")
plt.ylabel("Coefficient change (log scale)")
plt.title("Sensitivity of Polynomial Coefficients to an Outlier")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# Plot 6: Prediction sensitivity
# ----------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    list(prediction_changes.keys()),
    list(prediction_changes.values())
)

plt.ylabel("RMS prediction change")
plt.title("Sensitivity of Regression Curves to an Outlier")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


 