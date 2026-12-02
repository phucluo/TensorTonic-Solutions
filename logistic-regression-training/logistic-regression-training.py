import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    m, n = X.shape[0], X.shape[1]
    w = np.zeros(n)
    b = 0

    for _ in range(steps):
        dLdw = 0
        dLdb = 0
        for i in range(m):
            z = X[i] @ w + b
            dLdw += X[i] * (_sigmoid(z) - y[i])
            dLdb += (_sigmoid(z) - y[i])
        dLdw *= 1/m
        dLdb *= 1/m
        w = w - lr * dLdw
        b = b - lr * dLdb

    return (w, b)
