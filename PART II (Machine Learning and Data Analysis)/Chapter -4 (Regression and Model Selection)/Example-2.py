
"""
Exercise 4-2: Regression and Interpolation

Topics:
    1. Parabolic least-squares regression
    2. Squared error (E2)
    3. Linear interpolation
    4. Natural cubic spline interpolation
    5. Nonlinear least-squares regression
    6. Sensitivity to initial guesses
    7. Visualization and convergence analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline


# ==========================================================
# DATA
# ==========================================================

x = np.arange(1, 25, dtype=float)

y = np.array([
    75, 77, 76, 73, 69, 68, 63, 59,
    57, 55, 54, 52, 50, 50, 49, 49,
    49, 50, 54, 56, 59, 63, 67, 72
], dtype=float)

# Finer grid with step size 0.01
xnew = np.linspace(1, 24, 2301)

np.set_printoptions(precision=8, suppress=True)


# ==========================================================
# TASK 1: PARABOLIC LEAST-SQUARES REGRESSION
# ==========================================================

# Model: f(x) = Ax^2 + Bx + C

# Construct the design matrix
X = np.column_stack([
    x**2,
    x,
    np.ones_like(x)
])

# Construct the normal equations
M = X.T @ X
b = X.T @ y

# Solve the normal equations
theta_quad = np.linalg.solve(M, b)

A_quad, B_quad, C_quad = theta_quad


def f_quad(t):
    """Evaluate the quadratic regression model."""
    return A_quad*t**2 + B_quad*t + C_quad


yquad = f_quad(xnew)

print("\n" + "="*60)
print("TASK 1: PARABOLIC REGRESSION")
print("="*60)

print("Design matrix:\n", X)
print("Normal equation matrix:\n", M)
print("Right-hand-side vector:", b)
print("Regression coefficients:", theta_quad)


# ==========================================================
# TASK 2: CALCULATE SQUARED ERROR (E2)
# ==========================================================

E2_quad = np.sum((y - f_quad(x))**2)

print("\n" + "="*60)
print("TASK 2: SQUARED ERROR")
print("="*60)

print("Parabolic regression E2:", E2_quad)


# ==========================================================
# TASK 3: LINEAR INTERPOLATION
# ==========================================================

def linear_interpolation(t):
    """Evaluate piecewise linear interpolation."""

    # Identify the interval
    i = np.searchsorted(x, t, side="right") - 1
    i = np.clip(i, 0, len(x)-2)

    j = i + 1

    # Linear interpolation formula
    return y[i] + (y[j] - y[i]) * (
        t - x[i]
    ) / (x[j] - x[i])


# Evaluate on the finer grid
ylinear = linear_interpolation(xnew)

# Squared error at original observations
E2_linear = np.sum((y - linear_interpolation(x))**2)

# Verification
linear_verified = np.allclose(
    ylinear,
    np.interp(xnew, x, y)
)

print("\n" + "="*60)
print("TASK 3: LINEAR INTERPOLATION")
print("="*60)

print("Verification:", linear_verified)
print("Squared error:", E2_linear)


# ==========================================================
# TASK 4: NATURAL CUBIC SPLINE INTERPOLATION
# Direct matrix method
# ==========================================================

n = len(x)
m = n - 1

h = np.diff(x)

# Initialize coefficient matrix and RHS vector
M = np.zeros((4*m, 4*m))
b = np.zeros(4*m)


# ----------------------------------------------------------
# Condition 1: Interpolation at endpoints
# ----------------------------------------------------------

for i in range(m):

    # S_i(x_i) = y_i
    M[2*i, 4*i] = 1
    b[2*i] = y[i]

    # S_i(x_{i+1}) = y_{i+1}
    M[2*i+1, 4*i:4*i+4] = [
        1,
        h[i],
        h[i]**2,
        h[i]**3
    ]

    b[2*i+1] = y[i+1]


# ----------------------------------------------------------
# Condition 2: First derivative continuity
# ----------------------------------------------------------

for i in range(m-1):

    M[2*m+i, 4*i+1:4*i+4] = [
        1,
        2*h[i],
        3*h[i]**2
    ]

    M[2*m+i, 4*i+5] = -1


# ----------------------------------------------------------
# Condition 3: Second derivative continuity
# ----------------------------------------------------------

for i in range(m-1):

    M[3*m-1+i, 4*i+2:4*i+4] = [
        2,
        6*h[i]
    ]

    M[3*m-1+i, 4*i+6] = -2


# ----------------------------------------------------------
# Condition 4: Natural boundary conditions
# ----------------------------------------------------------

# S_0''(x_0) = 0
M[-2, 2] = 2

# S_{m-1}''(x_{n-1}) = 0
M[-1, -2:] = [2, 6*h[-1]]


# ----------------------------------------------------------
# Solve the linear system
# ----------------------------------------------------------

theta_spline = np.linalg.solve(M, b)

# Each row contains [a_i, b_i, c_i, d_i]
coefficients = theta_spline.reshape(m, 4)

# Preserve the spline matrix for visualization
M_spline = M.copy()


def spline(t):
    """Evaluate the manually constructed cubic spline."""

    t = np.asarray(t)

    # Identify the corresponding interval
    i = np.searchsorted(x, t, side="right") - 1
    i = np.clip(i, 0, m-1)

    # Extract polynomial coefficients
    a = coefficients[i, 0]
    b = coefficients[i, 1]
    c = coefficients[i, 2]
    d = coefficients[i, 3]

    # Local coordinate
    dx = t - x[i]

    return a + b*dx + c*dx**2 + d*dx**3


# Evaluate on the finer grid
yspline = spline(xnew)

# Calculate squared error
E2_spline = np.sum((y - spline(x))**2)

# Verification using SciPy
cs = CubicSpline(x, y, bc_type="natural")

spline_verified = np.allclose(
    yspline,
    cs(xnew)
)

print("\n" + "="*60)
print("TASK 4: CUBIC SPLINE INTERPOLATION")
print("="*60)

print("Matrix shape:", M.shape)
print("Matrix rank:", np.linalg.matrix_rank(M))
print("Nonzero entries:", np.count_nonzero(M))
print("Spline coefficients:\n", coefficients)
print("Verification:", spline_verified)
print("Squared error:", E2_spline)


# ==========================================================
# TASK 5: NONLINEAR LEAST-SQUARES REGRESSION
# Gauss-Newton Method
# ==========================================================

def cosine_model(t, theta):
    """Evaluate the nonlinear cosine model."""

    A, B, C = theta

    return A*np.cos(B*t) + C


def gauss_newton(x, y, theta0, max_iter=100, tau=1e-8):
    """
    Solve the nonlinear least-squares problem:

        min ||y - A*cos(B*x) - C||_2^2

    using the Gauss-Newton method.
    """

    theta = np.array(theta0, dtype=float)

    J = np.zeros((len(x), 3))

    error_history = []
    parameter_history = [theta.copy()]

    status = "Maximum iterations reached"
    iterations = 0

    for k in range(max_iter):

        iterations = k + 1

        # Extract current parameters
        A, B, C = theta

        # Evaluate model
        F = cosine_model(x, theta)

        # Residual vector
        r = y - F

        # Squared error
        E2 = np.sum(r**2)

        error_history.append(E2)

        # Construct Jacobian matrix
        J[:, 0] = np.cos(B*x)
        J[:, 1] = -A*x*np.sin(B*x)
        J[:, 2] = 1

        # Construct normal equations
        M = J.T @ J
        b = J.T @ r

        # Solve for parameter correction
        try:
            delta = np.linalg.solve(M, b)

        except np.linalg.LinAlgError:

            status = "Singular normal equation matrix"
            break

        # Check numerical stability
        if not np.all(np.isfinite(delta)):

            status = "Numerical instability"
            break

        # Update parameters
        theta_new = theta + delta

        if not np.all(np.isfinite(theta_new)):

            status = "Numerical instability"
            break

        theta = theta_new

        parameter_history.append(theta.copy())

        # Check convergence
        if np.linalg.norm(delta) < tau:

            status = "Converged"
            break

    # Final squared error using updated parameters
    final_error = np.sum(
        (y - cosine_model(x, theta))**2
    )

    error_history.append(final_error)

    return {
        "theta": theta,
        "error": final_error,
        "iterations": iterations,
        "status": status,
        "error_history": np.array(error_history),
        "parameter_history": np.array(parameter_history)
    }


# ----------------------------------------------------------
# Initial parameter estimation
# ----------------------------------------------------------

A0 = (max(y) - min(y))/2
B0 = 2*np.pi/24
C0 = (max(y) + min(y))/2

theta0 = np.array([A0, B0, C0])

# Perform nonlinear regression
result = gauss_newton(x, y, theta0)

theta_cos = result["theta"]

A_cos, B_cos, C_cos = theta_cos

E2_cos = result["error"]

ycos = cosine_model(xnew, theta_cos)

print("\n" + "="*60)
print("TASK 5: NONLINEAR REGRESSION")
print("="*60)

print("Initial parameters:", theta0)
print("Final parameters:", theta_cos)
print("Final squared error:", E2_cos)
print("Iterations:", result["iterations"])
print("Status:", result["status"])

if B_cos != 0:
    print("Estimated period:", 2*np.pi/abs(B_cos))


# ==========================================================
# TASK 6: SENSITIVITY TO INITIAL GUESSES
# ==========================================================

initial_guesses = [
    [A0, B0, C0],
    [10, 0.1, 60],
    [20, 0.5, 65],
    [5, 1.0, 50],
    [30, 2.0, 70]
]

results = []

print("\n" + "="*60)
print("TASK 6: SENSITIVITY TO INITIAL GUESSES")
print("="*60)

for i, guess in enumerate(initial_guesses):

    res = gauss_newton(x, y, guess)

    res["initial"] = np.array(guess)

    results.append(res)

    print(f"\nExperiment {i+1}")
    print("-"*40)

    print("Initial parameters:", res["initial"])
    print("Final parameters:", res["theta"])
    print("Squared error:", res["error"])
    print("Iterations:", res["iterations"])
    print("Status:", res["status"])


# ==========================================================
# ERROR COMPARISON
# ==========================================================

print("\n" + "="*60)
print("ERROR COMPARISON")
print("="*60)

print(f"{'Method':<30}{'Squared Error':>20}")
print("-"*50)

print(f"{'Parabolic regression':<30}{E2_quad:>20.8f}")
print(f"{'Linear interpolation':<30}{E2_linear:>20.8f}")
print(f"{'Cubic spline interpolation':<30}{E2_spline:>20.8f}")
print(f"{'Nonlinear cosine regression':<30}{E2_cos:>20.8f}")


# ==========================================================
# VISUALIZATION SETTINGS
# ==========================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "legend.fontsize": 10,
    "figure.dpi": 120
})


# ==========================================================
# FIGURE 1: COMPARISON OF ALL METHODS
# ==========================================================

plt.figure(figsize=(12, 7))

plt.scatter(
    x, y,
    color="black",
    s=35,
    label="Original observations",
    zorder=5
)

plt.plot(
    xnew, yquad,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Parabolic regression"
)

plt.plot(
    xnew, ylinear,
    color="green",
    linestyle=":",
    linewidth=2,
    label="Linear interpolation"
)

plt.plot(
    xnew, yspline,
    color="blue",
    linewidth=2,
    label="Natural cubic spline"
)

plt.plot(
    xnew, ycos,
    color="purple",
    linestyle="-.",
    linewidth=2,
    label="Nonlinear cosine regression"
)

plt.xlabel("Time (hours)")
plt.ylabel("Temperature")
plt.title("Comparison of Regression and Interpolation Methods")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


# ==========================================================
# FIGURE 2: INDIVIDUAL METHODS
# ==========================================================

fig, axs = plt.subplots(2, 2, figsize=(13, 9))

methods = [
    (yquad, "Parabolic Regression", "red"),
    (ylinear, "Linear Interpolation", "green"),
    (yspline, "Natural Cubic Spline", "blue"),
    (ycos, "Nonlinear Cosine Regression", "purple")
]

for ax, (values, title, color) in zip(axs.flat, methods):

    ax.scatter(
        x, y,
        color="black",
        s=25,
        label="Observations",
        zorder=5
    )

    ax.plot(
        xnew, values,
        color=color,
        linewidth=2,
        label=title
    )

    ax.set_title(title)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Temperature")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Regression and Interpolation",
    fontsize=17
)

fig.tight_layout()


# ==========================================================
# FIGURE 3: CUBIC SPLINE MATRIX SPARSITY
# ==========================================================

plt.figure(figsize=(7, 7))

plt.spy(M_spline, markersize=3)

plt.xlabel("Column index")
plt.ylabel("Row index")
plt.title("Cubic Spline Coefficient Matrix")

plt.tight_layout()


# ==========================================================
# FIGURE 4: INITIAL AND FINAL COSINE MODELS
# ==========================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    x, y,
    color="black",
    label="Observations",
    zorder=5
)

plt.plot(
    xnew,
    cosine_model(xnew, theta0),
    color="red",
    linestyle="--",
    linewidth=2,
    label="Initial guess"
)

plt.plot(
    xnew,
    ycos,
    color="blue",
    linewidth=2,
    label="Final fitted model"
)

plt.xlabel("Time (hours)")
plt.ylabel("Temperature")
plt.title("Gauss-Newton: Initial and Final Models")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


# ==========================================================
# FIGURE 5: GAUSS-NEWTON CONVERGENCE HISTORY
# ==========================================================

history = result["error_history"]

plt.figure(figsize=(9, 5))

plt.semilogy(
    np.arange(len(history)),
    history,
    "o-",
    linewidth=2,
    markersize=5
)

plt.xlabel("Iteration")
plt.ylabel("Squared error")
plt.title("Gauss-Newton Convergence History")

plt.grid(alpha=0.3, which="both")
plt.tight_layout()


# ==========================================================
# FIGURE 6: PARAMETER CONVERGENCE
# ==========================================================

parameters = result["parameter_history"]

fig, axs = plt.subplots(3, 1, figsize=(9, 9))

parameter_names = ["A", "B", "C"]

for i, ax in enumerate(axs):

    ax.plot(
        parameters[:, i],
        "o-",
        linewidth=2,
        markersize=4
    )

    ax.set_ylabel(parameter_names[i])
    ax.set_xlabel("Iteration")
    ax.set_title(
        f"Convergence of Parameter {parameter_names[i]}"
    )

    ax.grid(alpha=0.3)

fig.tight_layout()


# ==========================================================
# FIGURE 7: SENSITIVITY TO INITIAL GUESSES
# ==========================================================

fig, axs = plt.subplots(3, 2, figsize=(13, 12))

for i, (ax, res) in enumerate(zip(axs.flat, results)):

    ax.scatter(
        x, y,
        color="black",
        s=20,
        label="Observations",
        zorder=5
    )

    ax.plot(
        xnew,
        cosine_model(xnew, res["initial"]),
        color="red",
        linestyle="--",
        label="Initial guess"
    )

    ax.plot(
        xnew,
        cosine_model(xnew, res["theta"]),
        color="blue",
        linewidth=2,
        label="Final model"
    )

    ax.set_title(
        f"Experiment {i+1}: E2 = {res['error']:.3e}"
    )

    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Temperature")

    ax.legend()
    ax.grid(alpha=0.3)

# Remove unused subplot
fig.delaxes(axs.flat[-1])

fig.suptitle(
    "Sensitivity to Initial Parameter Guesses",
    fontsize=16
)

fig.tight_layout()


# ==========================================================
# FIGURE 8: COMPARATIVE CONVERGENCE HISTORY
# ==========================================================

plt.figure(figsize=(11, 6))

for i, res in enumerate(results):

    plt.semilogy(
        res["error_history"],
        linewidth=2,
        label=f"Experiment {i+1}: {res['status']}"
    )

plt.xlabel("Iteration")
plt.ylabel("Squared error")
plt.title("Effect of Initial Guesses on Convergence")

plt.legend()
plt.grid(alpha=0.3, which="both")
plt.tight_layout()


# ==========================================================
# DISPLAY ALL FIGURES
# ==========================================================

plt.show()
