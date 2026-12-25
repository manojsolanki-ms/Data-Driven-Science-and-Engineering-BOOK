# Exercise 4-3 — Polynomial Regression and Outlier Sensitivity

**Author:** Manoj Solanki  
**Topic:** Numerical linear algebra, machine learning and regularized least squares

## 1. Objective

Fit a degree-10 polynomial to 24 hourly temperature measurements using ordinary least squares (OLS), ridge regression, LASSO and elastic net. Compare fitting accuracy, coefficient magnitude, sparsity and sensitivity to a randomly corrupted observation.

The current implementation covers the clean-data and single-outlier experiments. Repeated random trials and coefficient variance analysis are described in Section 11 as extensions, not as completed experiments.

## 2. Dataset

The independent variable is time in hours, $x_i=i$, for $i=1,\ldots,24$.

| Hours | Temperatures |
|---|---|
| 1–8 | 75, 77, 76, 73, 69, 68, 63, 59 |
| 9–16 | 57, 55, 54, 52, 50, 50, 49, 49 |
| 17–24 | 49, 50, 54, 56, 59, 63, 67, 72 |

The original model is

$$f(x)=\sum_{k=0}^{10}\alpha_k x^k.$$

There are 24 observations and 11 unknown coefficients, so the fitting problem is overdetermined.

## 3. Input normalization and design matrix

### 3.1 Normalization

High polynomial powers can cause severe numerical ill-conditioning. For example, $24^{10}\approx6.34\times10^{13}$, whereas $24^0=1$.

Map the original interval to $[-1,1]$ using an affine transformation $z=ax+b$. Imposing $z(x_{\min})=-1$ and $z(x_{\max})=1$ gives

$$a=\frac{2}{x_{\max}-x_{\min}},\qquad b=-\frac{x_{\max}+x_{\min}}{x_{\max}-x_{\min}}.$$

Hence

$$z=2\frac{x-x_{\min}}{x_{\max}-x_{\min}}-1=\frac{2x-25}{23}.$$

Since $|z|\leq1$, all powers satisfy $|z^k|\leq1$. This reduces scale disparities but does not guarantee perfect conditioning.

### 3.2 Vandermonde matrix

In the normalized basis,

$$f(x)=\sum_{k=0}^{10}\beta_k z(x)^k.$$

The design matrix is

$$X=\begin{bmatrix}1&z_1&z_1^2&\cdots&z_1^{10}\\1&z_2&z_2^2&\cdots&z_2^{10}\\\vdots&\vdots&\vdots&\ddots&\vdots\\1&z_{24}&z_{24}^2&\cdots&z_{24}^{10}\end{bmatrix}\in\mathbb R^{24\times11}.$$

$$X\boldsymbol\beta\approx\mathbf y.$$

The exact rank is 11 because a nonzero polynomial of degree at most 10 cannot vanish at 24 distinct points. The spectral condition number is

$$\kappa_2(X)=\frac{\sigma_{\max}(X)}{\sigma_{\min}(X)}.$$

For full column rank, $\kappa_2(X^TX)=\kappa_2(X)^2$. This is why directly forming normal equations may worsen numerical accuracy.

In scikit-learn, the constant column is removed and the intercept is fitted separately. Write $Z=X[:,1:]$, $c=\beta_0$ and $w=(\beta_1,\ldots,\beta_{10})^T$. Then

$$\hat y=c\mathbf1+Zw.$$

The intercept is not penalized in any of the regularized models.

## 4. Regression methods

Define the residual and squared error by

$$r=\mathbf y-X\boldsymbol\beta,\qquad E_2=\|r\|_2^2.$$

### 4.1 Ordinary least squares

$$\min_{\boldsymbol\beta}\|\mathbf y-X\boldsymbol\beta\|_2^2.$$

Expanding the objective gives

$$E_2=\mathbf y^T\mathbf y-2\boldsymbol\beta^TX^T\mathbf y+\boldsymbol\beta^TX^TX\boldsymbol\beta.$$

Taking the gradient,

$$\nabla E_2=2X^T(X\boldsymbol\beta-\mathbf y).$$

The stationary point satisfies the normal equations

$$X^TX\boldsymbol\beta=X^T\mathbf y.$$

For full column rank,

$$\boldsymbol\beta_{OLS}=(X^TX)^{-1}X^T\mathbf y=X^+\mathbf y.$$

The residual is orthogonal to the column space: $X^Tr=0$. With a thin SVD $X=U\Sigma V^T$, the solution is $V\Sigma^{-1}U^T\mathbf y$. A direct least-squares solver is preferable to explicitly computing an inverse.

OLS minimizes training SSE but does not penalize large coefficients.

### 4.2 Ridge regression

Let $D=\operatorname{diag}(0,1,\ldots,1)$ so that the intercept is unpenalized.

$$J_R=\|\mathbf y-X\boldsymbol\beta\|_2^2+\lambda\boldsymbol\beta^TD\boldsymbol\beta.$$

$$\nabla J_R=2X^T(X\boldsymbol\beta-\mathbf y)+2\lambda D\boldsymbol\beta.$$

Therefore,

$$(X^TX+\lambda D)\boldsymbol\beta=X^T\mathbf y,$$

$$\boldsymbol\beta_R=(X^TX+\lambda D)^{-1}X^T\mathbf y.$$

Ridge shrinks coefficients and typically improves stability in correlated polynomial features. It does not generally produce exact zeros. The implementation uses `Ridge(alpha=0.1)`, where `alpha` equals $\lambda$ in this objective.

### 4.3 LASSO regression

The scikit-learn convention is

$$J_L(c,w)=\frac{1}{2n}\|\mathbf y-c\mathbf1-Zw\|_2^2+a\|w\|_1,$$

where $\|w\|_1=\sum_{k=1}^{10}|w_k|$ and $a=0.1$.

The subgradient of the absolute value is

$$\partial|t|=\begin{cases}\{1\}&t>0\\[-1,1]&t=0\\\{-1\}&t<0.\end{cases}$$

The optimality conditions are

$$\mathbf1^Tr=0,\qquad 0\in-\frac{Z^Tr}{n}+a\partial\|w\|_1.$$

Unlike ridge, LASSO can set coefficients exactly to zero. Coordinate descent minimizes the objective with respect to one coefficient at a time. Define the partial residual

$$r_j=\mathbf y-c\mathbf1-\sum_{k\ne j}Z_k w_k,$$

and the soft-thresholding operator

$$S(t,\gamma)=\operatorname{sign}(t)\max(|t|-\gamma,0).$$

For a nonzero feature column, the coordinate update is

$$w_j\leftarrow\frac{S(Z_j^Tr_j/n,a)}{\|Z_j\|_2^2/n}.$$

The intercept update is $c\leftarrow\operatorname{mean}(\mathbf y-Zw)$.

### 4.4 Elastic net regression

Elastic net combines L1 and squared L2 penalties:

$$J_{EN}(c,w)=\frac{1}{2n}\|\mathbf y-c\mathbf1-Zw\|_2^2+a\rho\|w\|_1+\frac{a(1-\rho)}{2}\|w\|_2^2.$$

Here $a=0.1$ and $\rho=0.5$.

The coefficient optimality condition is

$$0\in-\frac{Z^Tr}{n}+a\rho\partial\|w\|_1+a(1-\rho)w.$$

The coordinate descent update is

$$w_j\leftarrow\frac{S(Z_j^Tr_j/n,a\rho)}{\|Z_j\|_2^2/n+a(1-\rho)}.$$

Elastic net combines sparsity with shrinkage and can be useful for correlated features.

### 4.5 Comparison and regularization conventions

| Method | Penalty | Solver approach | Exact sparsity |
|---|---|---|---|
| OLS | None | Least-squares solver | Not promoted |
| Ridge | Squared L2 | Regularized least squares | Not promoted |
| LASSO | L1 | Coordinate descent | Promoted |
| Elastic net | L1 + squared L2 | Coordinate descent | Promoted |

The same numerical `alpha` does **not** imply equal regularization strength across estimators. Multiplying the LASSO objective by $2n$ yields an SSE-based L1 penalty of $2na$. For elastic net, the corresponding penalties are $2na\rho$ and $na(1-\rho)$. At $\rho=1$, elastic net has the LASSO objective; at $\rho=0$, its objective corresponds to ridge with $\lambda=na$. The latter is better solved with a dedicated ridge estimator.

The chosen parameters are illustrative, not optimized through cross-validation.

## 5. Clean-data model comparison

### 5.1 Prediction

Construct 2301 equally spaced points in $[1,24]$ with spacing 0.01. Apply the original normalization constants to the prediction grid and use the same feature powers as in training.

$$\hat f(x)=\hat c+\sum_{k=1}^{10}\hat w_k z(x)^k.$$

### 5.2 Evaluation metrics

| Metric | Definition | Interpretation |
|---|---|---|
| SSE ($E_2$) | $\sum_i(y_i-\hat y_i)^2$ | Total squared fitting error |
| MSE | $E_2/n$ | Mean squared fitting error |
| RMSE | $\sqrt{E_2/n}$ | Error in temperature units |
| Coefficient norm | $\sqrt{\sum_{k=1}^{10}\beta_k^2}$ | Magnitude of penalized coefficients |
| Sparsity count | $\#\{k\geq1:|\beta_k|>10^{-8}\}$ | Number of numerically nonzero penalized coefficients |
| $R^2$ | $1-E_2/\sum_i(y_i-\bar y)^2$ | Explained variation relative to a constant model |

MSE and RMSE are provided for reference; the current clean-data table reports SSE, coefficient norm, nonzero count and R². Training metrics alone cannot establish generalization performance.

## 6. Random data corruption

Choose $j$ uniformly from the 24 observation indices and define

$$\tilde y_i=\begin{cases}0&i=j\\y_i&i\ne j.\end{cases}$$

Equivalently, with $e_j$ the corresponding standard basis vector,

$$\tilde{\mathbf y}=\mathbf y-y_j e_j.$$

Only the response changes; the design matrix remains fixed. A copy of the original array prevents accidental modification. The random seed is 42, allowing reproducibility. All methods receive the same corrupted dataset and retain their original hyperparameters.

## 7. Error and sensitivity analysis

Let $f$ denote the clean fitted model and $\tilde f$ the model refitted on corrupted data.

$$E_{original}=\sum_i(y_i-f(x_i))^2,$$

$$E_{corrupt}=\sum_i(\tilde y_i-\tilde f(x_i))^2,$$

$$E_{recovery}=\sum_i(y_i-\tilde f(x_i))^2,$$

$$\Delta E_2=E_{recovery}-E_{original}.$$

Recovery error is particularly useful because it evaluates the corrupted model against the known clean observations. A small corrupted-data SSE alone does not establish robustness.

### 7.1 Coefficient sensitivity

$$\Delta_\beta=\|\tilde{\boldsymbol\beta}-\boldsymbol\beta\|_2.$$

This includes the intercept and is measured in the normalized basis.

### 7.2 Prediction sensitivity

On the fine grid with $N=2301$ points,

$$\Delta_f=\sqrt{\frac1N\sum_{i=1}^{N}[\tilde f(x_i)-f(x_i)]^2}.$$

This measures the change in the fitted curve in temperature units.

### 7.3 Mathematical sensitivity of OLS and ridge

For fixed $X$, both estimators are linear in the response. If $\delta y=-y_j e_j$, then

$$\delta\boldsymbol\beta_{OLS}=X^+\delta y,$$

$$\delta\boldsymbol\beta_R=(X^TX+\lambda D)^{-1}X^T\delta y.$$

For OLS, $\|\delta\boldsymbol\beta\|_2\leq\|\delta y\|_2/\sigma_{\min}(X)$. Small singular values can amplify perturbations. Ridge reduces many such amplification effects, while LASSO and elastic net may also change their active feature sets.

All four methods retain squared residual loss. Regularization can improve stability, but does not guarantee robustness to extreme response outliers. Robust losses such as Huber loss would be a separate experiment.

## 8. Python libraries and functions

### NumPy — numerical arrays and linear algebra

| Function | Use in this exercise |
|---|---|
| `np.arange(1, 25, dtype=float)` | Generate hourly observation points |
| `np.array(...)` | Store measured temperatures |
| `np.zeros((n, degree + 1))` | Allocate the Vandermonde matrix |
| `np.min`, `np.max` | Obtain normalization endpoints |
| `values**k` | Vectorized polynomial powers |
| `np.linalg.matrix_rank(X)` | Estimate numerical rank using singular values |
| `np.linalg.cond(X)` | Compute condition number (2-norm by default) |
| `np.linspace(...)` | Generate a fine prediction grid |
| `np.r_[intercept, coef]` | Combine intercept and slopes |
| `np.sum`, `np.mean`, `np.sqrt` | Evaluate SSE and RMS prediction changes |
| `np.linalg.norm(...)` | Compute Euclidean coefficient norms |
| `np.abs`, `np.count_nonzero` | Count coefficients exceeding a numerical tolerance |
| `np.random.default_rng(42)` | Create a reproducible random generator |
| `rng.integers(0, n)` | Select one zero-based observation index |
| `y.copy()` | Preserve the original response array |

### scikit-learn — regression and estimator management

| Class or method | Use |
|---|---|
| `LinearRegression()` | Fit unregularized least squares |
| `Ridge(alpha=0.1)` | Fit squared L2-regularized regression |
| `Lasso(alpha=0.1, max_iter=100000, tol=1e-8)` | Fit L1-regularized regression |
| `ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=100000, tol=1e-8)` | Fit combined L1/L2 regression |
| `model.fit(X_fit, y)` | Estimate coefficients from data |
| `model.predict(Xnew)` | Evaluate the trained model |
| `model.coef_` | Retrieve non-intercept coefficients |
| `model.intercept_` | Retrieve the constant coefficient |
| `model.score(X_fit, y)` | Calculate R² |
| `sklearn.base.clone(model)` | Create an unfitted estimator with identical hyperparameters |

`max_iter` limits coordinate descent iterations; `tol` controls convergence tolerance. A convergence warning should be investigated rather than ignored. `fit_intercept=True` is the default for these estimators.

### Matplotlib — scientific visualization

| Function | Use |
|---|---|
| `plt.figure(figsize=...)` | Create a figure |
| `plt.scatter(...)` | Display measured temperatures and outliers |
| `plt.plot(...)` | Draw fitted curves and coefficient profiles |
| `plt.subplots(2, 2, ...)` | Compare four methods in separate axes |
| `axs.ravel()` | Iterate over the four axes |
| `plt.bar(...)` | Compare sensitivity metrics |
| `plt.yscale('log')` | Display positive coefficient changes on a logarithmic scale |
| `plt.legend()`, `plt.grid()` | Improve readability |
| `plt.tight_layout()`, `plt.show()` | Arrange and display figures |

SciPy is not directly imported or used by the revised script; scikit-learn may use it internally.

## 9. Program organization

| Function | Responsibility |
|---|---|
| `normalize(values)` | Apply the fixed affine transformation |
| `design_matrix(values, degree)` | Construct polynomial feature columns |
| `get_coefficients(model)` | Extract the full coefficient vector |
| `squared_error(y_true, y_pred)` | Calculate SSE |
| `fit_models(estimators, X_train, y_train)` | Clone and fit all four estimators |

Workflow: data → normalization → feature construction → clean model training → coefficient and error comparison → random corruption → refitting → recovery and sensitivity analysis.

The script produces six figures: clean regression curves, coefficient profiles, corrupted observations, four clean-versus-corrupted curve comparisons, coefficient sensitivity and prediction sensitivity.

## 10. Installation and execution

Requires Python 3, NumPy, Matplotlib and scikit-learn.

```bash
python -m pip install numpy matplotlib scikit-learn
```

Run the Python script from Spyder or a terminal. The actual script filename may differ; use its saved filename in the command.

```bash
python Example-3.py
```

## 11. Extension: repeated trials and coefficient variance (pending)

For a more reliable comparison, perform $R$ random trials (for example, 1000) for each corruption count $m$. Select $m$ distinct indices without replacement within each trial, replace their temperatures with zero and fit all methods to the same corrupted dataset. Keep hyperparameters fixed to isolate response sensitivity.

For method $M$, store the coefficient vectors in a matrix $B_M\in\mathbb R^{R\times11}$. The empirical mean and sample variance of each coefficient are

$$\bar\beta_k=\frac1R\sum_{r=1}^{R}\beta_k^{(r)},$$

$$s_k^2=\frac1{R-1}\sum_{r=1}^{R}(\beta_k^{(r)}-\bar\beta_k)^2.$$

The covariance matrix is

$$C_\beta=\frac1{R-1}\sum_{r=1}^{R}(\boldsymbol\beta^{(r)}-\bar{\boldsymbol\beta})(\boldsymbol\beta^{(r)}-\bar{\boldsymbol\beta})^T.$$

Its diagonal contains the coefficient variances. The sum of variances is $\operatorname{tr}(C_\beta)$. NumPy can calculate these using `np.var(B, axis=0, ddof=1)` and `np.cov(B, rowvar=False, ddof=1)`.

### Conversion to the original polynomial basis

The exercise requests variances of the original loadings $\alpha_k$, whereas the implemented models fit $\beta_k$ in the normalized basis. Since $z=ax+b$, the binomial theorem gives

$$f(x)=\sum_{k=0}^{10}\beta_k(ax+b)^k=\sum_{k=0}^{10}\beta_k\sum_{j=0}^{k}\binom{k}{j}a^j b^{k-j}x^j.$$

Thus

$$\boxed{\alpha_j=\sum_{k=j}^{10}\binom{k}{j}a^j b^{k-j}\beta_k},\qquad a=2/23,\quad b=-25/23.$$

Define $T_{jk}=\binom{k}{j}a^j b^{k-j}$ for $k\geq j$ and zero otherwise. Then

$$\boldsymbol\alpha=T\boldsymbol\beta,\qquad C_\alpha=TC_\beta T^T.$$

The requested original-basis variances are the diagonal entries of $C_\alpha$. Convert every trial before computing sample variances, or use the covariance transformation above. Regularizing normalized coefficients is not equivalent to applying the same penalty to original-basis coefficients; this basis choice must be stated when interpreting results.

## 12. Conclusions and limitations

- OLS minimizes clean training SSE, but may amplify noise through ill-conditioned polynomial features.
- Ridge shrinks coefficients; LASSO promotes sparsity; elastic net combines both effects.
- Lower coefficient variance does not necessarily imply lower prediction error: regularization introduces bias.
- Compare recovery error and curve changes alongside coefficient stability. A single outlier experiment cannot establish a general robustness ranking.
- The current script uses fixed illustrative hyperparameters and normalized polynomial features. Cross-validation and repeated-trial variance calculations remain extensions.
- No numerical results are asserted here without running the corresponding experiment.

## 13. Documentation

- [NumPy documentation](https://numpy.org/doc/)
- [Matplotlib documentation](https://matplotlib.org/stable/)
- [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html)
- [scikit-learn clone](https://scikit-learn.org/stable/modules/generated/sklearn.base.clone.html)
