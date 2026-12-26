
# Example 1: Fisher Iris dataset

# The Iris dataset contains 150 flowers belonging to three species, with 50 observations per species.


# Each flower has four features:
# - Sepal length
# - Sepal width
# - Petal length
# - Petal width
# Therefore, using the Python convention of observations as rows,
# \[
# X\in\mathbb R^{150\times4}.
# \]

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

iris = load_iris()

X = iris.data
y = iris.target

print(X.shape)  # (150, 4)

# Plot petal length and petal width
for i in range(3):

    plt.scatter(
        X[y == i, 2],
        X[y == i, 3],
        label=iris.target_names[i]
    )

plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.legend()
plt.grid()
plt.show()
