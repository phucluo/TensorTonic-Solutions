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
    w = np.zeros(n + 1)
    X = np.hstack((X, np.ones((m, 1))))
    
    for _ in range(steps):
        dLdw = np.sum(X * (_sigmoid(X @ w) - y).reshape(-1,1), axis=0) / m
        w -= lr * dLdw

    return (w[:-1], float(w[-1]))
