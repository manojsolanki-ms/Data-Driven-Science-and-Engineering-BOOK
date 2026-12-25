
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# --------------------------------------------------
# 1. Observed data
# --------------------------------------------------

x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([1.2, 3.8, 9.3, 15.7, 25.2, 35.8])

# Regression model: y_hat = beta * x**2

def model(x, beta):
    return beta * x**2


# Explicit least-squares estimation
def least_squares(x, y):
    beta = np.sum(x**2 * y) / np.sum(x**4)
    return beta


# --------------------------------------------------
# 2. Three-fold cross-validation
# --------------------------------------------------

folds = [
    (np.array([2, 3, 4, 5]), np.array([0, 1])),
    (np.array([0, 1, 4, 5]), np.array([2, 3])),
    (np.array([0, 1, 2, 3]), np.array([4, 5]))
]

training_errors = []
validation_errors = []
beta_values = []

x_plot = np.linspace(0, 7, 400)

plt.figure(figsize=(9, 5))

# --------------------------------------------------
# 3. Training and validation
# --------------------------------------------------

for k, (train_idx, val_idx) in enumerate(folds):

    # Training data
    x_train = x[train_idx]
    y_train = y[train_idx]

    # Validation data
    x_val = x[val_idx]
    y_val = y[val_idx]

    # Estimate beta using training data only
    beta = least_squares(x_train, y_train)

    # Predictions
    y_train_pred = model(x_train, beta)
    y_val_pred = model(x_val, beta)

    # Mean squared errors
    train_mse = mean_squared_error(y_train, y_train_pred)
    val_mse = mean_squared_error(y_val, y_val_pred)

    beta_values.append(beta)
    training_errors.append(train_mse)
    validation_errors.append(val_mse)

    print(f"\nFold {k+1}")
    print("Training points:", x_train)
    print("Validation points:", x_val)
    print(f"Beta = {beta:.6f}")
    print("Validation predictions:", y_val_pred)
    print(f"Training MSE = {train_mse:.6f}")
    print(f"Validation MSE = {val_mse:.6f}")

    # Plot regression model for each fold
    plt.plot(x_plot, model(x_plot, beta), "--",
             label=f"Fold {k+1}: beta = {beta:.4f}")


# --------------------------------------------------
# 4. Average cross-validation error
# --------------------------------------------------

cv_error = np.mean(validation_errors)

print("\nAverage training MSE:", np.mean(training_errors))
print("Cross-validation MSE:", cv_error)


# --------------------------------------------------
# 5. Final model using all observations
# --------------------------------------------------

beta_final = least_squares(x, y)

y_pred = model(x, beta_final)

final_mse = mean_squared_error(y, y_pred)

print("\nFinal beta:", beta_final)
print("Final training MSE:", final_mse)
print(f"Final model: y = {beta_final:.6f} x^2")


# --------------------------------------------------
# 6. Plot fitted regression models
# --------------------------------------------------

plt.scatter(x, y, color="black", s=40,
            label="Observed data")

plt.plot(x_plot, x_plot**2, color="green",
         linewidth=2, label="Exact function")

plt.plot(x_plot, model(x_plot, beta_final),
         color="red", linewidth=2,
         label="Final least-squares model")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Three-Fold Cross-Validation")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 7. Plot training and validation errors
# --------------------------------------------------

fold_numbers = np.arange(1, 4)

plt.figure(figsize=(9, 5))

plt.plot(fold_numbers, training_errors, "o-",
         label="Training MSE")

plt.plot(fold_numbers, validation_errors, "s-",
         label="Validation MSE")

plt.axhline(cv_error, linestyle="--",
            label="Average validation MSE")

plt.xticks(fold_numbers)
plt.xlabel("Fold number")
plt.ylabel("Mean squared error")
plt.title("Cross-Validation Error Analysis")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
