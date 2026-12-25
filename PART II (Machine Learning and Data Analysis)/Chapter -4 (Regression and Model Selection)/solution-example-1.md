
# Exercise 4-1: Quadratic Least-Squares Regression

## 1. Problem Statement

Derive in closed form the $3 \times 3$ matrix which results from a least-squares regression to a parabolic fit

$$
f(x)=Ax^2+Bx+C.
$$

The objective is to determine the optimal coefficients $A$, $B$, and $C$ using the least-squares method.

---

## 2. Mathematical Formulation

Consider a set of $n$ observations:

$$
\{(x_i,y_i)\}_{i=1}^{n}.
$$

The quadratic regression model is given by

$$
\hat{y}_i=f(x_i)=Ax_i^2+Bx_i+C.
$$

The residual corresponding to the $i$-th observation is

$$
r_i=y_i-\hat{y}_i
=y_i-Ax_i^2-Bx_i-C.
$$

The objective function is defined as the sum of squared residuals:

$$
J(A,B,C)=\sum_{i=1}^{n}
(Ax_i^2+Bx_i+C-y_i)^2.
$$

Therefore, the optimization problem becomes

$$
\boxed{
\min_{A,B,C}
\sum_{i=1}^{n}
(Ax_i^2+Bx_i+C-y_i)^2
}
$$

---

## 3. Derivation of the Normal Equations

The necessary conditions for minimization are

$$
\frac{\partial J}{\partial A}=0,
\qquad
\frac{\partial J}{\partial B}=0,
\qquad
\frac{\partial J}{\partial C}=0.
$$

### 3.1 Differentiation with respect to A

$$
\frac{\partial J}{\partial A}
=
2\sum_{i=1}^{n}
(Ax_i^2+Bx_i+C-y_i)x_i^2=0.
$$

Expanding and rearranging,

$$
A\sum_{i=1}^{n}x_i^4
+B\sum_{i=1}^{n}x_i^3
+C\sum_{i=1}^{n}x_i^2
=
\sum_{i=1}^{n}x_i^2y_i.
$$

### 3.2 Differentiation with respect to B

$$
\frac{\partial J}{\partial B}
=
2\sum_{i=1}^{n}
(Ax_i^2+Bx_i+C-y_i)x_i=0.
$$

Expanding and rearranging,

$$
A\sum_{i=1}^{n}x_i^3
+B\sum_{i=1}^{n}x_i^2
+C\sum_{i=1}^{n}x_i
=
\sum_{i=1}^{n}x_iy_i.
$$

### 3.3 Differentiation with respect to C

$$
\frac{\partial J}{\partial C}
=
2\sum_{i=1}^{n}
(Ax_i^2+Bx_i+C-y_i)=0.
$$

Expanding and rearranging,

$$
A\sum_{i=1}^{n}x_i^2
+B\sum_{i=1}^{n}x_i
+nC
=
\sum_{i=1}^{n}y_i.
$$

---

## 4. Closed-Form Matrix Representation

Combining the three normal equations, we obtain

$$
\boxed{
\begin{bmatrix}
\displaystyle\sum_{i=1}^{n}x_i^4 &
\displaystyle\sum_{i=1}^{n}x_i^3 &
\displaystyle\sum_{i=1}^{n}x_i^2
\\
\displaystyle\sum_{i=1}^{n}x_i^3 &
\displaystyle\sum_{i=1}^{n}x_i^2 &
\displaystyle\sum_{i=1}^{n}x_i
\\
\displaystyle\sum_{i=1}^{n}x_i^2 &
\displaystyle\sum_{i=1}^{n}x_i &
n
\end{bmatrix}
\begin{bmatrix}
A\\
B\\
C
\end{bmatrix}
=
\begin{bmatrix}
\displaystyle\sum_{i=1}^{n}x_i^2y_i
\\
\displaystyle\sum_{i=1}^{n}x_iy_i
\\
\displaystyle\sum_{i=1}^{n}y_i
\end{bmatrix}
}
$$

This is the required $3\times3$ normal equation system.

Define

$$
S_k=\sum_{i=1}^{n}x_i^k,
\qquad k=0,1,2,3,4,
$$

where $S_0=n$, and

$$
T_k=\sum_{i=1}^{n}x_i^ky_i,
\qquad k=0,1,2.
$$

The system can be written compactly as

$$
\begin{bmatrix}
S_4&S_3&S_2\\
S_3&S_2&S_1\\
S_2&S_1&S_0
\end{bmatrix}
\begin{bmatrix}
A\\
B\\
C
\end{bmatrix}
=
\begin{bmatrix}
T_2\\
T_1\\
T_0
\end{bmatrix}.
$$

Equivalently,

$$
M\boldsymbol{\theta}=\mathbf{b},
$$

where

$$
\boldsymbol{\theta}=
\begin{bmatrix}
A\\B\\C
\end{bmatrix}.
$$

If $M$ is nonsingular, the unique solution is

$$
\boxed{
\boldsymbol{\theta}=M^{-1}\mathbf{b}
}
$$

---

## 5. Design Matrix Formulation

Define the design matrix

$$
X=
\begin{bmatrix}
x_1^2&x_1&1\\
x_2^2&x_2&1\\
\vdots&\vdots&\vdots\\
x_n^2&x_n&1
\end{bmatrix}
\in\mathbb{R}^{n\times3}.
$$

The observation vector is

$$
\mathbf{y}=
\begin{bmatrix}
y_1\\y_2\\\vdots\\y_n
\end{bmatrix}
\in\mathbb{R}^{n}.
$$

The least-squares problem becomes

$$
\min_{\boldsymbol{\theta}\in\mathbb{R}^3}
\|X\boldsymbol{\theta}-\mathbf{y}\|_2^2.
$$

Expanding the objective function,

$$
J(\boldsymbol{\theta})
=
(X\boldsymbol{\theta}-\mathbf{y})^T
(X\boldsymbol{\theta}-\mathbf{y}).
$$

Therefore,

$$
J(\boldsymbol{\theta})
=
\boldsymbol{\theta}^TX^TX\boldsymbol{\theta}
-2\boldsymbol{\theta}^TX^T\mathbf{y}
+\mathbf{y}^T\mathbf{y}.
$$

Taking the gradient,

$$
\nabla_{\boldsymbol{\theta}}J
=
2X^TX\boldsymbol{\theta}-2X^T\mathbf{y}.
$$

Setting the gradient equal to zero gives

$$
\boxed{
X^TX\boldsymbol{\theta}=X^T\mathbf{y}
}
$$

Hence, when $X$ has full column rank,

$$
\boxed{
\boldsymbol{\theta}
=(X^TX)^{-1}X^T\mathbf{y}
}
$$

Comparing with the previous formulation,

$$
M=X^TX,
\qquad
\mathbf{b}=X^T\mathbf{y}.
$$

---

## 6. Properties of the Normal Equation Matrix

### Symmetry

$$
M^T=(X^TX)^T=X^TX=M.
$$

Therefore, $M$ is symmetric.

### Positive Semidefiniteness

For any $\mathbf{v}\in\mathbb{R}^3$,

$$
\mathbf{v}^TM\mathbf{v}
=
\mathbf{v}^TX^TX\mathbf{v}
=
\|X\mathbf{v}\|_2^2
\geq 0.
$$

Therefore, $M$ is positive semidefinite.

### Positive Definiteness and Uniqueness

If $X$ has full column rank, then

$$
\mathbf{v}^TM\mathbf{v}>0,
\qquad
\forall\,\mathbf{v}\neq\mathbf{0}.
$$

Consequently, $M$ is symmetric positive definite.

For quadratic regression, this condition is satisfied when the dataset contains at least three distinct values of $x_i$.

The least-squares solution is then unique.

### Orthogonality of the Residual

Define the residual vector as

$$
\mathbf{r}=\mathbf{y}-X\boldsymbol{\theta}.
$$

Using the normal equations,

$$
X^T(\mathbf{y}-X\boldsymbol{\theta})=0.
$$

Hence,

$$
\boxed{X^T\mathbf{r}=0.}
$$

The residual vector is orthogonal to the column space of the design matrix.

---

## 7. Computational Algorithm

1. Define the observation vectors `x` and `y`.
2. Compute the required summations.
3. Construct the $3\times3$ normal equation matrix.
4. Construct the right-hand-side vector.
5. Solve the resulting linear system.
6. Evaluate the fitted quadratic polynomial.
7. Compute the residuals and regression errors.
8. Visualize the fitted polynomial.

---

## 8. Python Implementation

The following dataset is used as an illustrative numerical example, since the exercise does not specify numerical observations.

```python
import numpy as np
import matplotlib.pyplot as plt

# Given observations
x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([1.2, 3.8, 9.8, 15.7, 25.2, 35.8])

n = len(x)

# Compute summations
S0 = n
S1 = np.sum(x)
S2 = np.sum(x**2)
S3 = np.sum(x**3)
S4 = np.sum(x**4)

T0 = np.sum(y)
T1 = np.sum(x * y)
T2 = np.sum(x**2 * y)

# Construct the normal equation matrix
M = np.array([
    [S4, S3, S2],
    [S3, S2, S1],
    [S2, S1, S0]
])

# Construct the right-hand-side vector
b = np.array([T2, T1, T0])

# Solve the linear system
theta = np.linalg.solve(M, b)

A, B, C = theta

print("Normal equation matrix:\n", M)
print("\nRight-hand-side vector:\n", b)

print("\nRegression coefficients:")
print(f"A = {A:.6f}")
print(f"B = {B:.6f}")
print(f"C = {C:.6f}")

# Define the fitted polynomial
def f(x):
    return A*x**2 + B*x + C

# Compute predicted values
y_pred = f(x)

# Calculate residuals
residual = y - y_pred

# Error measurements
SSE = np.sum(residual**2)
MSE = np.mean(residual**2)
RMSE = np.sqrt(MSE)

SST = np.sum((y - np.mean(y))**2)
R2 = 1 - SSE / SST

print("\nError analysis:")
print(f"SSE  = {SSE:.6f}")
print(f"MSE  = {MSE:.6f}")
print(f"RMSE = {RMSE:.6f}")
print(f"R²   = {R2:.6f}")

# Generate smooth points
x_fit = np.linspace(x.min(), x.max(), 300)
y_fit = f(x_fit)

# Visualization
plt.figure(figsize=(9, 6))

plt.scatter(
    x, y,
    color="red",
    label="Observations",
    zorder=3
)

plt.plot(
    x_fit, y_fit,
    color="blue",
    linewidth=2,
    label="Quadratic regression"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Quadratic Least-Squares Regression")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "quadratic_regression.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
```

---

## 9. Alternative Python Implementation

The same problem can be solved directly using the design matrix.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([1.2, 3.8, 9.8, 15.7, 25.2, 35.8])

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
theta = np.linalg.solve(M, b)

A, B, C = theta

print("Regression coefficients:", theta)
```

### Numerically Stable Approach

Alternatively, the least-squares problem can be solved without explicitly constructing the normal equation matrix.

```python
theta, residuals, rank, singular_values = (
    np.linalg.lstsq(X, y, rcond=None)
)

A, B, C = theta

print("Regression coefficients:", theta)
print("Matrix rank:", rank)
print("Singular values:", singular_values)
```

For a full-column-rank matrix $X$,

$$
\kappa_2(X^TX)=\kappa_2(X)^2.
$$

Therefore, explicitly forming the normal equations may amplify numerical conditioning problems.

The direct least-squares approach is generally preferred for ill-conditioned problems.

---

## 10. Error Analysis

### Sum of Squared Errors (SSE)

$$
\mathrm{SSE}
=
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2.
$$

### Mean Squared Error (MSE)

$$
\mathrm{MSE}
=
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2.
$$

### Root Mean Squared Error (RMSE)

$$
\mathrm{RMSE}
=
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}.
$$

### Coefficient of Determination

For nonconstant observations,

$$
R^2=
1-
\frac{
\displaystyle\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}{
\displaystyle\sum_{i=1}^{n}(y_i-\bar{y})^2
},
$$

where

$$
\bar{y}=\frac{1}{n}\sum_{i=1}^{n}y_i.
$$

---

## 11. Regression Visualization

[Quadratic Least-Squares Regression]

---

## 12. Generalization to Polynomial Regression

For a polynomial of degree $p$,

$$
f(x)=\sum_{j=0}^{p}a_jx^j.
$$

Using the ascending coefficient ordering,

$$
\boldsymbol{\theta}
=
\begin{bmatrix}
a_0&a_1&\cdots&a_p
\end{bmatrix}^{T},
$$

the corresponding design matrix is

$$
X=
\begin{bmatrix}
1&x_1&x_1^2&\cdots&x_1^p\\
1&x_2&x_2^2&\cdots&x_2^p\\
\vdots&\vdots&\vdots&\ddots&\vdots\\
1&x_n&x_n^2&\cdots&x_n^p
\end{bmatrix}.
$$

The normal equation matrix has dimensions

$$
X^TX\in\mathbb{R}^{(p+1)\times(p+1)}.
$$

Its entries are given by

$$
\boxed{
M_{jk}=\sum_{i=1}^{n}x_i^{j+k},
\qquad j,k=0,1,\ldots,p.
}
$$

The right-hand-side entries are

$$
b_j=\sum_{i=1}^{n}x_i^jy_i,
\qquad j=0,1,\ldots,p.
$$

Therefore, the general polynomial least-squares system is

$$
\boxed{
\sum_{k=0}^{p}
\left(\sum_{i=1}^{n}x_i^{j+k}\right)a_k
=
\sum_{i=1}^{n}x_i^jy_i,
\qquad j=0,\ldots,p.
}
$$

The quadratic regression problem is the special case $p=2$.

---

## 13. Dependencies

- Python 3
- NumPy
- Matplotlib

Install the required libraries using

```bash
pip install numpy matplotlib
```

---

## 14. Conclusion

The quadratic least-squares regression problem reduces to
a symmetric $3\times3$ linear system.

The normal equations are obtained by minimizing the sum
of squared residuals with respect to the unknown
regression coefficients.

The final matrix formulation is

$$
\boxed{
X^TX\boldsymbol{\theta}=X^T\mathbf{y}.
}
$$

This formulation provides a mathematical foundation for
polynomial regression, approximation theory, numerical
linear algebra, and machine learning.
