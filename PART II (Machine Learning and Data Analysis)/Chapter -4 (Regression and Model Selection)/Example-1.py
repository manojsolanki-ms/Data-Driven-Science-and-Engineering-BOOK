import numpy as np
import matplotlib.pyplot as plt

# Given observations
x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([1.2, 3.8, 9.8, 15.7, 25.2, 35.8])

n = len(x)

# Calculate summations
S1 = np.sum(x)
S2 = np.sum(x**2)
S3 = np.sum(x**3)
S4 = np.sum(x**4)

# Construct the 3 x 3 matrix
M = np.array([
    [S4, S3, S2],
    [S3, S2, S1],
    [S2, S1, n]
])

# Construct the right-hand-side vector
b = np.array([
    np.sum(x**2 * y),
    np.sum(x * y),
    np.sum(y)
])

# Solve the linear system
A, B, C = np.linalg.solve(M, b)

print("Normal equation matrix:\n", M)
print("Right-hand-side vector:", b)

print("A =", A)
print("B =", B)
print("C =", C)



# Fitted polynomial
def f(x):
    return A*x**2 + B*x + C

# Generate smooth points
x_fit = np.linspace(min(x), max(x), 200)
y_fit = f(x_fit)

# Plot
plt.scatter(x, y, color='red', label='Observations')
plt.plot(x_fit, y_fit, color='blue',
         label='Quadratic fit')

plt.xlabel('x')
plt.ylabel('y')
plt.title('Quadratic Least-Squares Regression')
plt.legend()
plt.grid()
plt.show()


y_pred = f(x)

residual = y - y_pred

SSE = np.sum(residual**2)
MSE = np.mean(residual**2)
RMSE = np.sqrt(MSE)

print("SSE =", SSE)
print("MSE =", MSE)
print("RMSE =", RMSE)