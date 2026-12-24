
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

# Generate noisy data
np.random.seed(42)

N = 100
x = np.linspace(-1, 1, N)
y = x**2 + 0.05 * np.random.randn(N)

X = x.reshape(-1, 1)

# Separate independent test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define 5-fold cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

degrees = np.arange(1, 20)

train_errors = []
cv_errors = []

# Model selection
for degree in degrees:

    model = make_pipeline(
        PolynomialFeatures(degree, include_bias=False),
        LinearRegression()
    )

    model.fit(X_train, y_train)

    # Training error
    y_pred = model.predict(X_train)

    train_errors.append(
        mean_squared_error(y_train, y_pred)
    )

    # Cross-validation error
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_squared_error"
    )

    cv_errors.append(-np.mean(scores))

# Select the optimal degree
best_degree = degrees[np.argmin(cv_errors)]

print("Optimal polynomial degree:", best_degree)

# Train the selected model on all development data
best_model = make_pipeline(
    PolynomialFeatures(best_degree, include_bias=False),
    LinearRegression()
)

best_model.fit(X_train, y_train)

# Independent test error
test_error = mean_squared_error(
    y_test,
    best_model.predict(X_test)
)

print("Test MSE:", test_error)

# Plot training and validation errors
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

# Interpolation and extrapolation
x_plot = np.linspace(-2, 2, 400)

y_plot = best_model.predict(
    x_plot.reshape(-1, 1)
)

plt.figure(figsize=(9, 5))

plt.scatter(x, y, s=15, label="Noisy data")
plt.plot(x_plot, x_plot**2, label="Exact function")
plt.plot(x_plot, y_plot, "--", label="Selected model")

plt.axvspan(-1, 1, alpha=0.1, label="Observed domain")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Interpolation and Extrapolation")
plt.legend()
plt.grid(True)
plt.show()
