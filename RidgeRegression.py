
# Ridge Regression

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge


class RidgeRegression:

    def __init__(self):
        self.coef = None
        self.intercept = 0

    def fit(self, x, y, L=0.001):

        X = np.array(x)
        Y = np.array(y)

        # Add bias column
        Xb = np.concatenate(
            (np.ones((X.shape[0], 1)), X),
            axis=1
        )

        # Identity matrix
        I = np.eye(Xb.shape[1])

        # Don't penalize intercept
        I[0, 0] = 0

        # Ridge Regression closed-form solution
        A = np.linalg.inv(
            (Xb.T @ Xb) + (L * I)) @ (Xb.T @ Y)
        

        self.coef = A[1:]
        self.intercept = A[0]

    def predict(self, x):

        X = np.array(x)

        return X @ self.coef + self.intercept


reg = RidgeRegression()

x, y = fetch_california_housing(return_X_y=True)

reg.fit(x, y, L=1)

y_predict = reg.predict(x)

print("My Ridge Model:", r2_score(y, y_predict))


# Sklearn comparison
regsk = Ridge(alpha=1)
regsk.fit(x, y)

y_predict = regsk.predict(x)

print("Sklearn Ridge:", r2_score(y, y_predict))



