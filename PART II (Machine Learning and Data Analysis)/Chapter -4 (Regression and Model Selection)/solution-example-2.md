# Exercise 4-2 — Regression and Interpolation

**Data-Driven Science and Engineering | Chapter 4: Regression and Model Selection**

This mathematical solution compares quadratic least-squares regression, piecewise linear interpolation, natural cubic spline interpolation, and nonlinear cosine regression for 24 hourly temperature observations. All derivations are presented without programming code.

## 1. Given data

| Hour | Temperature | Hour | Temperature | Hour | Temperature |
|---:|---:|---:|---:|---:|---:|
|1|75|9|57|17|49|
|2|77|10|55|18|50|
|3|76|11|54|19|54|
|4|73|12|52|20|56|
|5|69|13|50|21|59|
|6|68|14|50|22|63|
|7|63|15|49|23|67|
|8|59|16|49|24|72|

Let $x_i=i$, $i=1,\ldots,24$, and let $y_i$ denote the corresponding observation. The fine evaluation grid is

$$t_k=1+0.01k,\qquad k=0,\ldots,2300.$$

Thus there are 2301 evaluation points, including both endpoints.

## 2. Parabolic least-squares regression

Seek a single quadratic polynomial

$$p(x)=Ax^2+Bx+C.$$

The objective is the sum of squared residuals (SSE):

$$E_2(A,B,C)=\sum_{i=1}^{24}(y_i-Ax_i^2-Bx_i-C)^2.$$

### 2.1 Derivation of normal equations

Setting the three partial derivatives to zero gives

$$\begin{aligned}
\frac{\partial E_2}{\partial A}&=-2\sum_i x_i^2(y_i-Ax_i^2-Bx_i-C)=0,\\
\frac{\partial E_2}{\partial B}&=-2\sum_i x_i(y_i-Ax_i^2-Bx_i-C)=0,\\
\frac{\partial E_2}{\partial C}&=-2\sum_i(y_i-Ax_i^2-Bx_i-C)=0.
\end{aligned}$$

Rearranging,

$$\begin{aligned}
A\sum_i x_i^4+B\sum_i x_i^3+C\sum_i x_i^2&=\sum_i x_i^2y_i,\\
A\sum_i x_i^3+B\sum_i x_i^2+C\sum_i x_i&=\sum_i x_iy_i,\\
A\sum_i x_i^2+B\sum_i x_i+24C&=\sum_i y_i.
\end{aligned}$$

Define

$$X=\begin{bmatrix}x_1^2&x_1&1\\x_2^2&x_2&1\\\vdots&\vdots&\vdots\\x_{24}^2&x_{24}&1\end{bmatrix},\qquad \theta=\begin{bmatrix}A\\B\\C\end{bmatrix}.$$

Then $E_2=\|y-X\theta\|_2^2$ and $\nabla E_2=2X^T(X\theta-y)$. Hence

$$\boxed{X^TX\theta=X^Ty.}$$

The columns of $X$ are linearly independent because a nonzero quadratic cannot vanish at 24 distinct points. Consequently $X^TX$ is positive definite, and the stationary point is the unique global minimizer.

### 2.2 Numerical solution

The required sums are

| Quantity | Value |
|---|---:|
| $\sum x_i$ | 300 |
| $\sum x_i^2$ | 4900 |
| $\sum x_i^3$ | 90000 |
| $\sum x_i^4$ | 1763020 |
| $\sum y_i$ | 1446 |
| $\sum x_iy_i$ | 17338 |
| $\sum x_i^2y_i$ | 284910 |

Thus

$$\begin{bmatrix}1763020&90000&4900\\90000&4900&300\\4900&300&24\end{bmatrix}\begin{bmatrix}A\\B\\C\end{bmatrix}=\begin{bmatrix}284910\\17338\\1446\end{bmatrix}.$$

Solving gives

$$\theta\approx\begin{bmatrix}0.18493463\\-5.26423533\\88.29545455\end{bmatrix}.$$

Therefore,

$$\boxed{p(x)=0.18493463x^2-5.26423533x+88.29545455.}$$

## 3. Squared error

Using the unrounded coefficients,

$$E_2(p)=\sum_{i=1}^{24}[y_i-p(x_i)]^2=\boxed{172.35927638}.$$

An equivalent expression follows from the normal equations:

$$\begin{aligned}E_2&=y^Ty-2\theta^TX^Ty+\theta^TX^TX\theta\\&=y^Ty-\theta^TX^Ty.\end{aligned}$$

Here $E_2$ denotes SSE, not its square root or the mean squared error. The corresponding RMSE is $\sqrt{E_2/24}\approx2.67986$.

## 4. Piecewise linear interpolation

On each interval $[x_i,x_{i+1}]$, define $L_i(t)=a_i+b_i(t-x_i)$ and impose

$$L_i(x_i)=y_i,\qquad L_i(x_{i+1})=y_{i+1}.$$

Writing $h_i=x_{i+1}-x_i$, the first condition gives $a_i=y_i$ and the second gives $b_i=(y_{i+1}-y_i)/h_i$. Hence

$$\boxed{L_i(t)=y_i+\frac{y_{i+1}-y_i}{h_i}(t-x_i).}$$

Equivalently,

$$L_i(t)=\frac{x_{i+1}-t}{h_i}y_i+\frac{t-x_i}{h_i}y_{i+1}.$$

For this unit-spaced grid, $h_i=1$ and $i=\min(\lfloor t\rfloor,23)$ for $1\le t\le24$. The endpoint convention ensures that $t=24$ uses the last interval.

For example, $t=3.45$ lies in $[3,4]$:

$$L(3.45)=76+(73-76)(0.45)=\boxed{74.65}.$$

There are 23 linear pieces. The interpolant is continuous, but its derivative need not be continuous at the knots. Because $L(x_i)=y_i$, its nodal SSE is exactly zero in exact arithmetic.

## 5. Natural cubic spline: direct matrix formulation

No tridiagonal reduction is used. For $i=1,\ldots,23$, define

$$S_i(t)=a_i+b_i(t-x_i)+c_i(t-x_i)^2+d_i(t-x_i)^3.$$

Its derivatives are

$$S_i'(t)=b_i+2c_i(t-x_i)+3d_i(t-x_i)^2,$$

$$S_i''(t)=2c_i+6d_i(t-x_i).$$

There are $23\times4=92$ unknowns.

### 5.1 Endpoint interpolation

For every interval,

$$\boxed{a_i=y_i},\qquad \boxed{a_i+h_ib_i+h_i^2c_i+h_i^3d_i=y_{i+1}}.$$

These provide 46 equations.

### 5.2 First derivative continuity

At each interior knot, $S_i'(x_{i+1})=S_{i+1}'(x_{i+1})$. Substitution yields

$$\boxed{b_i+2h_ic_i+3h_i^2d_i-b_{i+1}=0},\qquad i=1,\ldots,22.$$

These provide 22 equations.

### 5.3 Second derivative continuity

Impose $S_i''(x_{i+1})=S_{i+1}''(x_{i+1})$. Thus

$$\boxed{2c_i+6h_id_i-2c_{i+1}=0},\qquad i=1,\ldots,22.$$

These provide 22 equations.

### 5.4 Natural boundary conditions

Choose zero second derivative at both endpoints:

$$S_1''(x_1)=0,\qquad S_{23}''(x_{24})=0.$$

Therefore,

$$\boxed{2c_1=0},\qquad \boxed{2c_{23}+6h_{23}d_{23}=0}.$$

These provide the final two equations. The natural boundary condition is a modeling choice; other spline boundary conditions produce different interpolants.

### 5.5 Global matrix assembly

Arrange the unknowns interval by interval:

$$q=(a_1,b_1,c_1,d_1,\ldots,a_{23},b_{23},c_{23},d_{23})^T.$$

The full system is $Mq=F$, with $M\in\mathbb R^{92\times92}$ and $F\in\mathbb R^{92}$. The following table specifies every nonzero block of the matrix. All unlisted entries are zero. Column blocks correspond to the four coefficients of each interval.

| Condition | Block $i$ | Block $i+1$ | RHS |
|---|---|---|---|
| Left endpoint | $(1,0,0,0)$ | — | $y_i$ |
| Right endpoint | $(1,h_i,h_i^2,h_i^3)$ | — | $y_{i+1}$ |
| First derivative | $(0,1,2h_i,3h_i^2)$ | $(0,-1,0,0)$ | 0 |
| Second derivative | $(0,0,2,6h_i)$ | $(0,0,-2,0)$ | 0 |
| Left boundary | $(0,0,2,0)$ in first block | — | 0 |
| Right boundary | $(0,0,2,6h_{23})$ in last block | — | 0 |

The rows are ordered as follows (one-based indices):

| Rows | Equations |
|---|---:|
| 1–46: interpolation | 46 |
| 47–68: first derivative | 22 |
| 69–90: second derivative | 22 |
| 91–92: boundary | 2 |
| Total | 92 |

The matrix has $23(1+4)+22(4+3)+3=272$ nonzero entries.

### 5.6 Uniqueness

Consider the homogeneous problem, in which every nodal value is zero. Integrating by parts twice on each interval gives

$$\int_{x_i}^{x_{i+1}}(S_i'')^2\,dt=[S_i''S_i'-S_i'''S_i]_{x_i}^{x_{i+1}},$$

because $S_i^{(4)}=0$. Summing over intervals, the terms involving $S_i$ vanish at every knot, interior terms involving $S_i''S_i'$ cancel by continuity, and endpoint terms vanish by the natural conditions. Thus $\int_1^{24}(S'')^2\,dt=0$. Each piece is linear; continuity of the first derivative makes the spline globally linear. Since its nodal values vanish, it is identically zero. The square system therefore has a trivial null space and is invertible.

### 5.7 Numerical coefficients

The solution of the spline conditions gives the following coefficients (rounded to eight decimal places). Each polynomial uses its own local coordinate $t-i$.

| Interval | $a_i$ | $b_i$ | $c_i$ | $d_i$ |
|---|---:|---:|---:|---:|
| [1, 2] | 75.00000000 | 2.70064418 | 0.00000000 | -0.70064418 |
| [2, 3] | 77.00000000 | 0.59871164 | -2.10193254 | 0.50322090 |
| [3, 4] | 76.00000000 | -2.09549074 | -0.59226984 | -0.31223943 |
| [4, 5] | 73.00000000 | -4.21674869 | -1.52898811 | 1.74573680 |
| [5, 6] | 69.00000000 | -2.03751451 | 3.70822229 | -2.67070778 |
| [6, 7] | 68.00000000 | -2.63319327 | -4.30390105 | 1.93709433 |
| [7, 8] | 63.00000000 | -5.42971240 | 1.50738192 | -0.07766952 |
| [8, 9] | 59.00000000 | -2.64795712 | 1.27437336 | -0.62641624 |
| [9, 10] | 57.00000000 | -1.97845912 | -0.60487535 | 0.58333447 |
| [10, 11] | 55.00000000 | -1.43820641 | 1.14512805 | -0.70692164 |
| [11, 12] | 54.00000000 | -1.26871522 | -0.97563686 | 0.24435209 |
| [12, 13] | 52.00000000 | -2.48693269 | -0.24258060 | 0.72951328 |
| [13, 14] | 50.00000000 | -0.78355403 | 1.94595925 | -1.16240521 |
| [14, 15] | 50.00000000 | -0.37885118 | -1.54125639 | 0.92010757 |
| [15, 16] | 49.00000000 | -0.70104125 | 1.21906633 | -0.51802508 |
| [16, 17] | 49.00000000 | 0.18301616 | -0.33500892 | 0.15199275 |
| [17, 18] | 49.00000000 | -0.03102341 | 0.12096934 | 0.91005406 |
| [18, 19] | 50.00000000 | 2.94107747 | 2.85113154 | -1.79220901 |
| [19, 20] | 54.00000000 | 3.26671351 | -2.52549550 | 1.25878199 |
| [20, 21] | 56.00000000 | 1.99206848 | 1.25085047 | -0.24291895 |
| [21, 22] | 59.00000000 | 3.76501257 | 0.52209362 | -0.28710620 |
| [22, 23] | 63.00000000 | 3.94788123 | -0.33922497 | 0.39134374 |
| [23, 24] | 67.00000000 | 4.44346251 | 0.83480624 | -0.27826875 |

For example, the first polynomial is

$$S_1(t)=75+2.70064418(t-1)-0.70064418(t-1)^3.$$

At $t=2$, this gives $77$, as required. On the third interval,

$$S_3(t)=76-2.09549074(t-3)-0.59226984(t-3)^2-0.31223943(t-3)^3.$$

Therefore $S(3.45)\approx74.90864171$. Evaluating the appropriate polynomial at each $t_k$ produces the fine-grid interpolant. The spline belongs to $C^2([1,24])$, and $E_2(S)=0$ in exact arithmetic.

## 6. Nonlinear cosine regression

Seek the model

$$f(x;\theta)=A\cos(Bx)+C,\qquad \theta=(A,B,C)^T.$$

The objective is

$$\boxed{E_2(\theta)=\sum_{i=1}^{24}[y_i-A\cos(Bx_i)-C]^2.}$$

The model is linear in $A,C$ for fixed $B$, but nonlinear in the full parameter vector. A single fixed normal equation system cannot determine all three parameters.

### 6.1 Initial estimates

Using the observed maximum and minimum and an assumed 24-hour initial period,

$$A^{(0)}=\frac{77-49}{2}=14,\qquad B^{(0)}=\frac{2\pi}{24},\qquad C^{(0)}=\frac{77+49}{2}=63.$$

These are starting estimates, not constraints on the optimized parameters.

### 6.2 Residual and Jacobian

Let $r_i(\theta)=y_i-f(x_i;\theta)$. The model derivatives are

$$\frac{\partial f}{\partial A}=\cos(Bx),\qquad \frac{\partial f}{\partial B}=-Ax\sin(Bx),\qquad \frac{\partial f}{\partial C}=1.$$

Define the model Jacobian (the residual Jacobian is its negative):

$$J=\begin{bmatrix}\cos(Bx_1)&-Ax_1\sin(Bx_1)&1\\\cos(Bx_2)&-Ax_2\sin(Bx_2)&1\\\vdots&\vdots&\vdots\\\cos(Bx_{24})&-Ax_{24}\sin(Bx_{24})&1\end{bmatrix}.$$

Then $\nabla E_2=-2J^Tr$. The first-order stationarity condition is $J^Tr=0$.

### 6.3 Derivation of the Gauss–Newton method

Linearize the model at the current iterate:

$$f(\theta+\Delta\theta)\approx f(\theta)+J\Delta\theta.$$

Hence

$$r(\theta+\Delta\theta)\approx r(\theta)-J\Delta\theta.$$

The correction minimizes the linearized objective

$$Q(\Delta\theta)=\|r-J\Delta\theta\|_2^2.$$

Expanding,

$$Q=r^Tr-2\Delta\theta^TJ^Tr+\Delta\theta^TJ^TJ\Delta\theta.$$

Setting its gradient to zero yields

$$\boxed{J^TJ\Delta\theta=J^Tr.}$$

When $J$ has full column rank, the correction is uniquely determined. Update

$$\boxed{\theta^{(k+1)}=\theta^{(k)}+\Delta\theta^{(k)}.}$$

The exact Hessian of the original objective is

$$\nabla^2 E_2=2J^TJ-2\sum_i r_i\nabla^2 f(x_i;\theta).$$

Gauss–Newton neglects the residual-weighted second derivative term. This approximation is often effective near a solution with small residuals, but it does not guarantee global convergence or monotonic error reduction.

### 6.4 Explicit normal equations at each iteration

Write $u_i=\cos(Bx_i)$ and $v_i=-Ax_i\sin(Bx_i)$. Then

$$\begin{bmatrix}\sum u_i^2&\sum u_iv_i&\sum u_i\\\sum u_iv_i&\sum v_i^2&\sum v_i\\\sum u_i&\sum v_i&24\end{bmatrix}\begin{bmatrix}\Delta A\\\Delta B\\\Delta C\end{bmatrix}=\begin{bmatrix}\sum u_ir_i\\\sum v_ir_i\\\sum r_i\end{bmatrix}.$$

Recompute this system after every update. Stop when $\|\Delta\theta\|_2<10^{-8}$ or after 100 iterations. A small correction is a numerical stopping criterion, not proof of global optimality.

### 6.5 Numerical solution

For the physically motivated starting guess, the undamped Gauss–Newton iteration converges in 8 iterations to

$$\theta\approx(14.61218485,\;0.21453597,\;62.98773577)^T.$$

Thus

$$\boxed{f(x)=14.61218485\cos(0.21453597x)+62.98773577.}$$

The initial SSE is $1293.66305290$ and the final SSE is $\boxed{37.58421080}$, a reduction of approximately 97.09%. The fitted period is $T=2\pi/|B|\approx29.29$ hours. It is an estimated model parameter, not evidence that the true physical temperature cycle has this period.

## 7. Sensitivity to initial guesses

Applying the same undamped iteration to five different starting vectors gives the following representative double-precision results. Iteration counts and high-frequency solutions can be sensitive to rounding and numerical conditioning.

| Initial $(A,B,C)$ | Final $(A,B,C)$ | Final SSE | Iterations | Status |
|---|---|---:|---:|---|
| $(14,2\pi/24,63)$ | $(14.612185,0.214536,62.987736)$ | 37.5842 | 8 | Converged |
| $(10,0.1,60)$ | $(-3.284687,0.687174,59.998038)$ | 2015.9576 | 48 | Converged |
| $(20,0.5,65)$ | $(-1.594188,8.779571,60.181943)$ | 2114.5402 | 36 | Converged |
| $(5,1,50)$ | $(-1.771737,1.203983,60.151805)$ | 2107.3091 | 45 | Converged |
| $(30,2,70)$ | $(-1.076118,1.983666,60.200917)$ | 2130.8913 | 50 | Converged |

The first starting vector gives the smallest SSE among these trials. This does not establish global optimality. The frequency dependence is oscillatory, and different initial guesses may lead to different stationary points. Moreover, for integer sampling times, frequencies differing by integer multiples of $2\pi$ give identical nodal predictions; the continuous curves between observations need not agree. The symmetry $\cos(-Bx)=\cos(Bx)$ also makes the sign of frequency unidentifiable.

## 8. Final comparison

| Method | Nodal SSE | Number of coefficients | Characteristic |
|---|---:|---:|---|
| Parabolic regression | 172.35927638 | 3 | Global quadratic approximation |
| Linear interpolation | 0 | 46 | Continuous piecewise linear curve |
| Natural cubic spline | 0 | 92 | Twice continuously differentiable interpolant |
| Cosine regression | 37.58421080 | 3 | Nonlinear global approximation |

The spline and linear interpolation errors are zero in exact arithmetic because interpolation enforces every observed value. This does not establish superior predictive accuracy at unseen times. The cosine model provides a smaller training SSE than the quadratic model for the reported solution, while using the same number of parameters. A validation dataset would be needed to assess generalization.

## 9. Conclusion

Linear least squares yields a unique solution through a fixed normal equation system. Cubic spline interpolation uses a larger directly assembled linear system incorporating endpoint values, derivative continuity, and natural boundary conditions. Nonlinear least squares instead requires successive linearizations and depends on the initial parameter vector. These examples illustrate the distinction between approximation, interpolation, and iterative nonlinear optimization.
