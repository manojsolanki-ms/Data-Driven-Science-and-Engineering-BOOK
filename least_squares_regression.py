"""Select a polynomial model using explicit least-squares fitting."""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error

# Six observations of an approximately quadratic relationship.
x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([1.2, 3.8, 9.8, 15.7, 25.2, 35.8])


def polynomial_design(values, degree):
    """Build a least-squares matrix with an intercept and polynomial powers."""
    return np.vander(
        np.asarray(values).reshape(-1),
        N=degree + 1,
        increasing=True,
    )


# Each pair contains zero-based row indices for training and validation.
# These correspond to the requested sample-value folds:
# train [3, 4, 5, 6], [1, 2, 5, 6], and [1, 2, 3, 4].
folds = [
    (np.array([2, 3, 4, 5]), np.array([0, 1])),
    (np.array([0, 1, 4, 5]), np.array([2, 3])),
    (np.array([0, 1, 2, 3]), np.array([4, 5])),
]

print("Cross-validation fold sample values (train/validation):")
for fold_index, (train_indices, validation_indices) in enumerate(folds, start=1):
    print(
        f"Fold {fold_index}: train {x[train_indices]}, "
        f"validation {x[validation_indices]}"
    )

# Compare polynomial degrees 1 through 19 using their fold validation errors.
degrees = np.arange(3)
training_errors = []
validation_errors = []

for degree in degrees:
    design_matrix = polynomial_design(x, degree)
    coefficients, *_ = np.linalg.lstsq(design_matrix, y, rcond=None)
    training_predictions = design_matrix @ coefficients
    training_errors.append(mean_squared_error(y, training_predictions))

    fold_errors = []
    for train_indices, validation_indices in folds:
        fold_design = polynomial_design(x[train_indices], degree)
        fold_coefficients, *_ = np.linalg.lstsq(
            fold_design, y[train_indices], rcond=None
        )
        validation_predictions = (
            polynomial_design(x[validation_indices], degree) @ fold_coefficients
        )
        fold_errors.append(
            mean_squared_error(y[validation_indices], validation_predictions)
        )

    validation_errors.append(np.mean(fold_errors))

# Select the degree with the lowest average validation MSE.
best_index = int(np.argmin(validation_errors))
best_degree = int(degrees[best_index])
print("Optimal polynomial degree:", best_degree)
print("Cross-validation MSE:", validation_errors[best_index])

# Refit the selected polynomial on all observations by least squares.
best_coefficients, *_ = np.linalg.lstsq(
    polynomial_design(x, best_degree), y, rcond=None
)
print("Least-squares coefficients:", best_coefficients)

# Plot the training and validation errors for each candidate degree.
plt.figure(figsize=(9, 5))
plt.semilogy(degrees, training_errors, "o-", label="Training error")
plt.semilogy(degrees, validation_errors, "s-", label="Cross-validation error")
plt.axvline(best_degree, linestyle="--", label="Selected degree")
plt.xlabel("Polynomial degree")
plt.ylabel("Mean squared error")
plt.title("Least-Squares Model Selection Using Cross-Validation")
plt.legend()
plt.grid(True)
plt.show()

# Compare the fitted model with the observations across and beyond their range.
x_plot = np.linspace(x.min() - 1, x.max() + 1, 400)
y_plot = polynomial_design(x_plot, best_degree) @ best_coefficients

plt.figure(figsize=(9, 5))
plt.scatter(x, y, s=15, label="Observed data")
plt.plot(x_plot, x_plot**2, label="Reference curve")
plt.plot(x_plot, y_plot, "--", label="Least-squares model")
plt.axvspan(x.min(), x.max(), alpha=0.1, label="Observed domain")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Polynomial Least-Squares Fit")
plt.legend()
plt.grid(True)
plt.show()
