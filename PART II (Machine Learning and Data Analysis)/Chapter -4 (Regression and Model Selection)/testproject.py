"""Compare polynomial models and visualize their interpolation behavior."""

# NumPy creates and reshapes the sample data; Matplotlib displays the results.
import numpy as np
import matplotlib.pyplot as plt

# Scikit-learn provides cross-validation, polynomial features, linear
# regression, and mean-squared-error calculations.
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

# Generate reproducible noisy observations of the function y = x^2.
# The fixed seed makes the random noise identical each time the script runs.
np.random.seed(42)

N = 6
x = np.array([1,2,3,4,5,6])
y = np.array([1.2,3.8,9.8,15.7,25.2,35.8])


# x = np.linspace(-1, 1, N)
# y = x**2 + 0.05 * np.random.randn(N)
# print("Sample data shape:", x.shape, y.shape)
# print("Sample data:\n", np.column_stack((x, y)))

# Scikit-learn expects each input feature in its own column, so convert x
# from a one-dimensional array into a two-dimensional feature matrix.
X = x.reshape(-1, 1)

# print("Feature matrix shape:", X )


# Use the requested 3-fold split over all six samples. Each pair contains
# zero-based row indices for (training samples, validation samples).
cv = [
    (np.array([2, 3, 4, 5]), np.array([0, 1])),
    (np.array([0, 1, 4, 5]), np.array([2, 3])),
    (np.array([0, 1, 2, 3]), np.array([4, 5])),
]
print("Cross-validation fold sample values (train/validation):")
for fold_idx, (train_idx, validation_idx) in enumerate(cv, start=1):
    print(
        f"Fold {fold_idx}: train {x[train_idx]}, "
        f"validation {x[validation_idx]}"
    )


# Try polynomial degrees 1 through 19 and record each model's training and
# cross-validation errors so their fit and generalization can be compared.
degrees = np.arange(1, 20)

train_errors = []

cv_errors = []

# Fit each candidate on all samples for its training error, then evaluate it
# using the specified held-out folds. The pipeline creates polynomial features
# before fitting linear regression.
for degree in degrees:

    model = make_pipeline(
        PolynomialFeatures(degree, include_bias=False),
        LinearRegression()
    )

    model.fit(X, y)

    # Training MSE measures fit on all samples and is not an independent
    # estimate of generalization performance.
    y_pred = model.predict(X)

    train_errors.append(
        mean_squared_error(y, y_pred)
    )

    # Cross-validation evaluates the candidate on the requested held-out folds.
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="neg_mean_squared_error"
    )

    cv_errors.append(-np.mean(scores))

# Choose the degree with the smallest average validation error.
best_degree = degrees[np.argmin(cv_errors)]

print("Optimal polynomial degree:", best_degree)
print("Cross-validation MSE:", cv_errors[np.argmin(cv_errors)])

# Refit the selected model on all six samples.
best_model = make_pipeline(
    PolynomialFeatures(best_degree, include_bias=False),
    LinearRegression()
)

best_model.fit(X, y)

# Compare training and cross-validation errors across degrees. A widening
# gap can indicate overfitting; the dashed line marks the selected degree.
plt.figure(figsize=(9, 5))

plt.semilogy(
    degrees, train_errors, "o-",
    label="Training error"
)

plt.semilogy(
    degrees, cv_errors, "s-",
    label="Cross-validation error"
)

plt.axvline(
    best_degree,
    linestyle="--",
    label="Selected degree"
)

plt.xlabel("Polynomial degree")
plt.ylabel("Mean squared error")
plt.title("Model Selection Using Cross-Validation")
plt.legend()
plt.grid(True)
plt.show()

# Predict across a wider x-range than the observed data. Predictions inside
# the observed domain are interpolation; outside it, they are extrapolation,
# which can be less reliable for polynomial models.
x_plot = np.linspace(x.min() - 1, x.max() + 1, 400)

y_plot = best_model.predict(
    x_plot.reshape(-1, 1)
)

plt.figure(figsize=(9, 5))

# Show the noisy samples, the true generating function, and the fitted model.
# The shaded region identifies the range covered by the observed x-values.
plt.scatter(x, y, s=15, label="Noisy data")
plt.plot(x_plot, x_plot**2, label="Exact function")
plt.plot(x_plot, y_plot, "--", label="Selected model")

plt.axvspan(x.min(), x.max(), alpha=0.1, label="Observed domain")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Interpolation and Extrapolation")
plt.legend()
plt.grid(True)
plt.show()
