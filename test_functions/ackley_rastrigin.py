import numpy as np


def ackley(X):
    """
    X: np.array of shape (n_samples, 2)
    Returns: np.array of shape (n_samples,)
    """
    x1, x2 = X[:, 0], X[:, 1]
    a = 20
    b = 0.2
    c = 2 * np.pi
    term1 = -a * np.exp(-b * np.sqrt(0.5 * (x1**2 + x2**2)))
    term2 = -np.exp(0.5 * (np.cos(c * x1) + np.cos(c * x2)))
    return term1 + term2 + a + np.e
# Rastrigin function (minimization)
def rastrigin(X):
    """
    X: np.array of shape (n_samples, 2)
    Returns: np.array of shape (n_samples,)
    """
    x1, x2 = X[:, 0], X[:, 1]
    A = 10
    return A * 2 + ((x1-10))**2 - A * np.cos(2 * np.pi * (x1-10)) + ((x2-10)**2 - A * np.cos(2 * np.pi * x2))